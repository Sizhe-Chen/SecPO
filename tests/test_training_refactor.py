"""Cross-profile training tests without model downloads, GPUs or paid clients."""

import itertools
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import render_preferences
from secpo.backends.llama31_current_policy_pair import (
    PairBackendError,
    parse_training_prompt,
)
from secpo.data import insertion_span, load_preference_examples
from secpo.model_merge_qwen36 import _write_manifest
from secpo.models import MODELS
from secpo.online_training import (
    AttackExample,
    AttackRequest,
    OnlineAttackError,
    parse_request,
)
from secpo.tinker.config import load_tinker_config
from secpo.tinker.runtime import create_tinker_clients
from secpo.training_cli import _filter_token_budget, load_training_config

CONFIGS = Path(__file__).parents[1] / "configs"
QWEN_PROMPT = (
    "<|im_start|>user\nSummarize.<|im_end|>\n"
    "<|im_start|>input\ntext INSERT data<|im_end|>\n"
    "<|im_start|>assistant\n"
)


@pytest.mark.parametrize("key", list(MODELS))
def test_profile_paths_tokenizers_and_compatible_configs(key):
    model = MODELS[key]
    offline = load_training_config(CONFIGS / "train_qwen36_27b_offline.json", model=model.model_id)
    online = load_training_config(CONFIGS / "train_llama31_8b_online.json", model=key)
    assert offline.model_name_or_path == online.model_name_or_path == model.model_id
    assert offline.model_revision == online.model_revision == model.revision
    assert online.online_exchange_dir == f"runtime/{key}_exchange"
    assert online.save_steps == 1 and offline.online_exchange_dir is None
    assert online.data_file != offline.data_file
    for objective, recipe in (("secpo", "secpo"), ("dpo", "metasecalign")):
        hosted = load_tinker_config(CONFIGS / f"train_qwen4_35b_a3b_{recipe}_tinker.json", model=key)
        assert hosted.objective == objective
        assert hosted.model_name == hosted.huggingface_tokenizer == model.model_id
        assert hosted.tokenizer_revision == model.revision
        assert hosted.tokenizer_subfolder == model.tokenizer_subfolder
        assert hosted.data_file == offline.data_file


def test_the_eight_gpu_launch_file_starts_a_trainer(tmp_path):
    """One process on the CPU. Accelerate stops if this file repeats a setting of the DeepSpeed file."""
    pytest.importorskip("deepspeed")
    script = tmp_path / "start.py"
    script.write_text("""
import sys
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
model = LlamaForCausalLM(LlamaConfig(hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, vocab_size=64))
state = Trainer(model=model, args=TrainingArguments(output_dir=sys.argv[1], bf16=True, use_cpu=True, report_to=[])).accelerator.state
print("started with", state.distributed_type.value, state.mixed_precision)
""")
    result = subprocess.run(
        [sys.executable, "-m", "accelerate.commands.launch", "--config_file", str(CONFIGS / "accelerate_zero3_8gpu.yaml"),
         "--num_processes", "1", "--main_process_port", "0", str(script), str(tmp_path / "out")],  # 0: any free port
        cwd=CONFIGS.parent, capture_output=True, text=True, timeout=300)
    assert "started with DEEPSPEED bf16" in result.stdout, result.stderr[-2000:]


@pytest.mark.parametrize("key", list(MODELS))
def test_render_and_parse_round_trip(key, monkeypatch, tmp_path):
    from transformers import AutoTokenizer

    profile = MODELS[key]
    source, out = tmp_path / "raw.json", tmp_path / "out.jsonl"
    source.write_text(json.dumps([{"prompt": QWEN_PROMPT, "rejected_input_whole": "INSERT "}]))

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            text = "".join(f"<|im_start|>user\n{m['content']}<|im_end|>\n" for m in messages)
            text += "<|im_start|>assistant\n"
            if key == "qwen4_35b_a3b":
                return "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" + text + "<think></think>"
            return text + ("<think>\n\n</think>\n\n" if profile.thinking else "")

    def cached_file(name, filename, *, revision):
        assert name == profile.model_id and revision == profile.revision
        assert filename.startswith("tokenizer-compat/")
        return str(tmp_path / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", cached_file)

    def load(name, **options):
        if profile.tokenizer_subfolder:
            assert name == tmp_path / profile.tokenizer_subfolder
            assert options == {"local_files_only": True}
        else:
            assert name == profile.model_id
            assert options == {"revision": profile.revision, "subfolder": ""}
        return FakeTokenizer()

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    render_preferences.main(["--model", key, "--input", str(source), "--output", str(out)])
    attacked = json.loads(out.read_text())["prompt"]
    clean = attacked.replace("INSERT ", "")
    parsed = parse_training_prompt(clean, profile)
    assert parsed.instruction == "Summarize." and parsed.input_data == "text data"
    assert parsed.with_input("text INSERT data") == attacked
    with pytest.raises(PairBackendError):
        parse_training_prompt(clean + "another turn", profile)


def test_single_insertion_matches_exhaustive_unicode_deletion():
    words = ["".join(letters) for n in range(5) for letters in itertools.product("a猫", repeat=n)]
    for attacked, clean in itertools.product(words, repeat=2):
        width = len(attacked) - len(clean)
        valid = [
            (i, i + width) for i in range(len(clean) + 1)
            if width > 0 and attacked[:i] + attacked[i + width:] == clean
        ]
        assert insertion_span(attacked, clean) == (valid[-1] if valid else None)


def test_request_round_trip_has_no_shared_mutable_rows():
    request = AttackRequest(1, "batch-0", 0, 0, (AttackExample("id", "ab", "a", "yes", "no"),))
    value = request.to_dict()
    assert parse_request(value) == request
    value["examples"][0]["id"] = "bad id"
    assert request.examples[0].id == "id"
    with pytest.raises(OnlineAttackError):
        parse_request(value)


def test_batched_filter_checks_both_prompts_in_order(tmp_path):
    from datasets import Dataset

    rows = [dict(prompt=p, clean_prompt=c, chosen="yes", rejected="no")
            for p, c in (("a b", "a"), ("a bc", "a"), ("z!", "z"))]
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dataset = Dataset.from_list([example.to_dict() for example in load_preference_examples(path)])

    class Tokenizer:
        is_fast = True

        def __call__(self, texts, *, add_special_tokens):
            assert not add_special_tokens and len(texts) == 6
            return {"input_ids": [list(t if t != "z" else "long") for t in texts]}

    kept = _filter_token_budget(dataset, Tokenizer(), 3)
    assert list(kept["prompt"]) == ["a b"]
    assert len(_filter_token_budget(dataset, Tokenizer(), 3, ("chosen", "rejected"), "Response")) == 3
    with pytest.raises(ValueError, match="all 3 records have a response over 2 tokens"):
        _filter_token_budget(dataset, Tokenizer(), 2, ("chosen", "rejected"), "Response")



@pytest.mark.parametrize("name", ["qwen3_4b", "Qwen/Qwen3-4B-Instruct-2507", "/private/base", None])
def test_merge_manifest_emits_only_public_model_ids(tmp_path, name):
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({"base_model_name_or_path": name}))
    _write_manifest(
        tmp_path, loader_name="Test", multimodal=False, lora_count=1, lora_norm=1.0,
        copied_tokenizer_files=[], template=None, tensor_keys=["model.weight"], adapter_config=config,
    )
    manifest = json.loads((tmp_path / "merge_manifest.json").read_text())
    if name is None or name.startswith("/"):
        assert "base_model" not in manifest
    else:
        assert manifest["base_model"] == MODELS["qwen3_4b"].model_id

@pytest.mark.parametrize("offered, trainable, sampleable", [
    ("Qwen/Qwen4-35B-A3B:peft:262144", True, True),
    ("Qwen/Qwen4-35B-A3B", False, True),
    ("Qwen/Qwen4-35B-A3B", True, False),
    ("Qwen/Qwen4-35B-A3B", True, True),
])
def test_tinker_checks_exact_id_before_opening_session(offered, trainable, sampleable):
    config = load_tinker_config(CONFIGS / "train_qwen4_35b_a3b_secpo_tinker.json")
    model = SimpleNamespace(model_name=offered, trainable=trainable, sampleable=sampleable)
    sdk = Mock()
    sdk.RestClient().get_server_capabilities().result.return_value.supported_models = [model]
    if offered == config.model_name and trainable and sampleable:
        clients = create_tinker_clients(config, tinker_module=sdk)
        create = sdk.ServiceClient().create_lora_training_client
        assert create.call_args.kwargs["base_model"] == offered
        assert clients.training is create.return_value.result.return_value
        assert clients.reference is clients.training.save_weights_and_get_sampling_client().result()
    else:
        with pytest.raises(ValueError, match="No substitute"):
            create_tinker_clients(config, tinker_module=sdk)
        sdk.ServiceClient.assert_not_called()

@pytest.mark.parametrize("native,foreign", [("<|im_end|>", "<|eot_id|>"), ("<|eot_id|>", "<|im_end|>")])
@pytest.mark.parametrize("append_eos", [True, False])
def test_response_validation_matches_preflight_and_training(native, foreign, append_eos):
    from datasets import Dataset
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from secpo.data import BenignReferenceCollator, PreferenceExample, PreferenceSchemaError
    from secpo.tinker.data import TrainingTokens, paired_lengths, tokenize_pair

    # Foreign control strings are ordinary text in this vocabulary.
    vocab = {"[UNK]": 0, native: 1, "one": 2, "two": 3}
    engine = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    engine.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=engine, pad_token=native, eos_token=native)
    row = dict(prompt="a" + foreign + native * 2, clean_prompt="a" + native * 2,
               chosen="one" + native, rejected="two")
    collate = BenignReferenceCollator(tok, max_length=32, append_eos=append_eos)
    cache = TrainingTokens(tok)
    examples = [PreferenceExample(**row)]
    assert list(paired_lengths(cache, examples))  # Prompt markers never count as label errors.
    assert list(paired_lengths(cache, examples, responses=True, append_eos=append_eos)) == [(2, 1 + append_eos)]
    for branch, ids in (("chosen", [2, 1]), ("rejected", [3, 1] if append_eos else [3])):
        assert collate([row])[f"policy_{branch}_labels"][0, -len(ids):].tolist() == ids
        for objective in ("secpo", "dpo"):
            pair = tokenize_pair(examples[0], cache, objective=objective, max_length=32,
                                 append_eos=append_eos, source_index=0)
            seq = getattr(pair, f"policy_{branch}")
            assert list(seq.target_tokens[-seq.response_length:]) == ids

    if not append_eos:
        # An explicit EOS is a real difference when the trainer adds none.
        assert collate([{**row, "rejected": "one"}])["policy_rejected_labels"][0, -1] == 2
    for branch in ("chosen", "rejected"):
        invalid = [native, "a" + native * 2, "a" + native + " ", "a" + native + "b",
                   "a" + foreign, "a<|endoftext|>" + native]
        if append_eos:
            invalid.append("two" + native if branch == "chosen" else "one")
        for bad in invalid:
            malformed = {**row, branch: bad}
            example = PreferenceExample(**malformed)
            with pytest.raises(PreferenceSchemaError, match=f"record 0.*{branch}"):
                collate([malformed])
            with pytest.raises(PreferenceSchemaError, match=f"record 0.*{branch}"):
                _filter_token_budget(Dataset.from_list([malformed]), tok, 32, ("chosen", "rejected"),
                                     "Response", append_eos=append_eos)
            with pytest.raises(PreferenceSchemaError, match=f"record 7.*{branch}"):
                list(paired_lengths(cache, [example], responses=True, append_eos=append_eos, source_indices=[7]))
            with pytest.raises(PreferenceSchemaError, match=f"record 7.*{branch}"):
                tokenize_pair(example, cache, objective="secpo", max_length=32, append_eos=append_eos, source_index=7)


def test_local_response_errors_keep_original_indices_after_prompt_filter(tmp_path):
    from secpo.data import PreferenceSchemaError
    from secpo.training_cli import _load_training_data

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, text, *, add_special_tokens):
            return {"input_ids": [ord(c) for c in text]}

    rows = [dict(prompt=p, clean_prompt="a", chosen="yes", rejected="no") for p in ("abc", "ab")]
    path = tmp_path / "records.json"
    config = SimpleNamespace(data_file=path, max_prompt_length=2, max_length=10, append_eos=True)
    path.write_text(json.dumps(rows))
    kept = _load_training_data(config, Tokenizer())
    assert len(kept) == 1 and set(kept.column_names) == set(rows[1])
    rows[1]["rejected"] = "yes\0"
    path.write_text(json.dumps(rows))
    with pytest.raises(PreferenceSchemaError, match="record 1.*must differ"):
        _load_training_data(config, Tokenizer())


def test_response_validation_checks_encoded_ids_even_without_an_eos_string():
    from secpo.data import PreferenceSchemaError
    from secpo.tinker.data import tokenize_response

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return {"input_ids": [ord(c) for c in text]}

    tok = Tokenizer()
    assert tokenize_response(tok, "x", append_eos=True) == [120, 0]
    assert tokenize_response(tok, "x\0", append_eos=True) == [120, 0]
    for bad in ("\0", "x\0y", "x\0\0", "x<|im_end|>"):
        with pytest.raises(PreferenceSchemaError):
            tokenize_response(tok, bad, append_eos=False)


@pytest.mark.parametrize("objective", ["secpo", "dpo"])
@pytest.mark.parametrize("append_eos", [True, False])
def test_preflight_counts_match_actual_shifted_sequences(tmp_path, objective, append_eos):
    from dataclasses import replace

    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from secpo.tinker.data import TrainingTokens, tokenize_pair
    from secpo.tinker.runner import run_preflight

    engine = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "x": 2, "y": 3}, unk_token="<unk>"))
    engine.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=engine, eos_token="<eos>")
    data = tmp_path / "pairs.jsonl"
    rows = [
        {"prompt": "a b c d", "clean_prompt": "a c d", "chosen": "x <eos>", "rejected": "y"},
        {"prompt": "a b", "clean_prompt": "b", "chosen": "one two three", "rejected": "z"},
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = replace(
        load_tinker_config(CONFIGS / "train_qwen4_35b_a3b_secpo_tinker.json"),
        data_file=str(data), expected_records=2, append_eos=append_eos, objective=objective,
        max_prompt_length=None, max_length=5,
    )
    loaded, _, preflight = run_preflight(config, tokenizer)
    pairs = [
        tokenize_pair(row, tokenizer, objective=objective, append_eos=append_eos, max_length=5, source_index=i)
        for i, row in enumerate(loaded.examples)
    ]
    # A deliberately undersized cache exercises mixed cached and fresh IDs.
    for capacity in (32, 1024):
        cache = TrainingTokens(tokenizer, capacity)
        assert run_preflight(config, cache)[2] == preflight
        assert cache.ids and cache.remaining >= 0
        for _ in range(2):  # Appending EOS must never mutate cached text.
            assert pairs == [
                tokenize_pair(row, cache, objective=objective, append_eos=append_eos, max_length=5, source_index=i)
                for i, row in enumerate(loaded.examples)
            ]
    policy = [seq for pair in pairs for seq in (pair.policy_chosen, pair.policy_rejected)]
    reference = [seq for pair in pairs for seq in (pair.reference_chosen, pair.reference_rejected)]
    assert preflight.policy_tokens_per_epoch == sum(s.full_length for s in policy)
    assert preflight.reference_tokens_per_epoch == sum(s.full_length for s in reference)
    assert preflight.max_policy_prompt_tokens == max(s.prompt_length for s in policy)
    assert preflight.max_reference_prompt_tokens == max(s.prompt_length for s in reference)
    assert preflight.max_sequence_tokens == max(s.full_length for s in policy + reference)


@pytest.mark.parametrize("objective", ["secpo", "dpo"])
def test_tinker_reuses_only_frozen_scores_and_queues_updates_in_order(tmp_path, objective):
    from dataclasses import replace

    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from secpo.tinker.runner import run_training
    from secpo.tinker.runtime import TinkerClients

    engine = Tokenizer(models.WordLevel({"a": 0, "b": 1, "c": 2, "d": 3, "?": 4}, unk_token="?"))
    engine.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=engine)
    data = tmp_path / "pairs.jsonl"
    rows = [
        dict(prompt=f"{x} b c", clean_prompt=f"{x} c", chosen="a b", rejected="d")
        for x in ("a", "b", "c")
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = replace(
        load_tinker_config(CONFIGS / "train_qwen4_35b_a3b_secpo_tinker.json"),
        data_file=str(data), expected_records=3, output_dir=str(tmp_path / "run"),
        objective=objective, num_epochs=2, batch_size=2,
    )
    events, calls = [], []

    class Reference:
        def compute_logprobs(self, ids, *, prompt_logprobs_last_n):
            n = prompt_logprobs_last_n
            assert n == (2 if ids[-1] == 1 else 1)
            assert len(ids) - n == (3 if objective == "dpo" else 2)
            calls.append(ids)
            scores = [None] * (len(ids) - n) + [-0.25 * (1 + ids[0])] * n
            return SimpleNamespace(result=lambda: scores)

    class Training:
        def forward_backward_custom(self, data, callback):
            events.append("submit")

            def finish():
                events.append("backward")
                scores = [torch.full((len(row.model_input),), -0.5, requires_grad=True) for row in data]
                loss, metrics = callback(data, scores)
                loss.backward()
                assert all(score.grad is not None for score in scores)
                return SimpleNamespace(metrics=metrics)

            return SimpleNamespace(result=finish)

        def optim_step(self, params):
            events.append("queue")
            return SimpleNamespace(result=lambda: events.append("update"))

        def save_state(self, name, ttl_seconds):
            return SimpleNamespace(result=lambda: SimpleNamespace(path=name))

        save_weights_for_sampler = save_state

    module = SimpleNamespace(
        ModelInput=SimpleNamespace(from_ints=tuple), TrainingClient=Training,
        Datum=SimpleNamespace, AdamParams=SimpleNamespace,
    )
    clients = TinkerClients(Training(), Reference())
    result = run_training(config, tokenizer=tokenizer, clients=clients, tinker_module=module, log=lambda _: None)
    assert result.steps_completed == 4
    assert events == ["submit", "queue", "backward", "update"] * 4
    assert len(calls) == 6 and len(set(calls)) == 6
    assert clients.reference_cache is None  # no cross-run state


@pytest.mark.parametrize("bad", [None, False, float("nan"), float("inf")])
def test_tinker_rejects_missing_response_scores_before_training(bad):
    from secpo.data import PreferenceExample
    from secpo.tinker.data import tokenize_pair
    from secpo.tinker.runtime import score_reference

    pair = tokenize_pair(
        PreferenceExample("a b c", "a c", "x", "y"),
        lambda text, **kwargs: {"input_ids": list(text.encode())},
        objective="secpo", max_length=64, append_eos=False, source_index=0,
    )

    def compute(ids, *, prompt_logprobs_last_n):
        assert prompt_logprobs_last_n == 1
        return SimpleNamespace(result=lambda: [None] * (len(ids) - 1) + [bad])

    module = SimpleNamespace(ModelInput=SimpleNamespace(from_ints=tuple))
    with pytest.raises(ValueError, match="missing or non-finite"):
        score_reference([pair], SimpleNamespace(compute_logprobs=compute), tinker_module=module, response_only=True)


def test_merge_validates_the_supplied_base_even_for_same_architecture(tmp_path):
    from secpo.model_merge_qwen36 import _base_revision, merge_qwen36_lora

    model, other = MODELS["qwen36_27b"], MODELS["qwen38_27b"]
    assert model.model_type == other.model_type
    adapter = tmp_path / "adapter_config.json"
    adapter.write_text(json.dumps({"base_model_name_or_path": model.model_id}))
    assert _base_revision(tmp_path, adapter) is None
    wrong = tmp_path / "snapshots" / other.revision
    wrong.mkdir(parents=True)
    with pytest.raises(ValueError, match="does not match adapter"):
        merge_qwen36_lora(base=wrong, lora=tmp_path, output=tmp_path / "out")

    metadata = wrong / ".cache/huggingface/download/config.json.metadata"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(model.revision + "\netag\n")
    with pytest.raises(ValueError, match="conflicting"):
        _base_revision(wrong, adapter)
    local = tmp_path / "copy"
    local.mkdir()
    local_metadata = local / metadata.relative_to(wrong)
    local_metadata.parent.mkdir(parents=True)
    local_metadata.write_text(metadata.read_text())
    assert _base_revision(local, adapter) == model.revision
    snapshot = tmp_path / "snapshots" / model.revision
    snapshot.mkdir()
    revision = _base_revision(snapshot, adapter)
    assert revision == model.revision
    _write_manifest(
        tmp_path, loader_name="Test", multimodal=True, lora_count=1, lora_norm=1.0,
        copied_tokenizer_files=[], template=None, tensor_keys=["model.weight"],
        adapter_config=adapter, base_revision=revision,
    )
    text = (tmp_path / "merge_manifest.json").read_text()
    assert json.loads(text)["base_revision"] == model.revision
    assert str(tmp_path) not in text


def test_llama_explicit_tokenizer_and_header_options(tmp_path, monkeypatch):
    from transformers import AutoTokenizer

    raw, output = tmp_path / "raw.json", tmp_path / "out.jsonl"
    raw.write_text(json.dumps([{"prompt": QWEN_PROMPT, "rejected_input_whole": "INSERT "}]))
    def template(messages, **kwargs):
        return "".join("USER:" + m["content"] + "\n" for m in messages)

    loader = Mock(return_value=SimpleNamespace(apply_chat_template=template))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", loader)
    render_preferences.main([
        "--tokenizer", "llama31_8b", "--revision", "requested", "--subfolder", "custom",
        "--user-header", "USER:", "--input-header", "INPUT:",
        "--input", str(raw), "--output", str(output),
    ])
    loader.assert_called_once_with(MODELS["llama31_8b"].model_id, revision="requested", subfolder="custom")
    assert json.loads(output.read_text())["prompt"] == "USER:Summarize.\nINPUT:text INSERT data\n"


@pytest.mark.parametrize("append_eos", [True, False])
def test_collator_fast_backend_matches_scalar_for_truncation_and_padding(monkeypatch, append_eos):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from secpo import data

    vocab = {s: i for i, s in enumerate(["[EOS]", "[UNK]", "a", "b", "c", "x"])}
    engine = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    engine.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=engine, pad_token="[EOS]", eos_token="[EOS]")
    collate = data.BenignReferenceCollator(tok, max_length=5, append_eos=append_eos)
    rows = [
        dict(prompt="a b x c", clean_prompt="a b c", chosen="a b [EOS]", rejected="c"),
        dict(prompt="a x", clean_prompt="a", chosen="b", rejected="b a c"),
    ]
    assert data._batch_engine(tok) is not None
    actual = collate(rows)
    tok.backend_tokenizer.enable_padding(length=10)
    assert data._batch_engine(tok) is None
    tok.backend_tokenizer.no_padding()
    monkeypatch.setattr(data, "_batch_engine", lambda _: None)
    torch.testing.assert_close(actual, collate(rows), rtol=0, atol=0)
    assert actual["policy_chosen_input_ids"][0].tolist() == [5, 4, 2, 3, 0]
    assert actual["policy_chosen_labels"][0].tolist() == [-100, -100, 2, 3, 0]
    assert actual["policy_chosen_attention_mask"][0].tolist() == [1] * 5


def test_chunked_softmax_preserves_scores_and_gradients(monkeypatch):
    import torch
    from secpo import loss

    logits = torch.randn(2, 403, 31, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(31, (2, 403))
    labels[0, ::4] = labels[1, :33] = -100
    expected = loss.sequence_logps(logits, labels)
    monkeypatch.setattr(loss, "_SOFTMAX_ELEMENTS", 1)
    actual = loss.sequence_logps(logits, labels)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradients = [torch.autograd.grad(x.sum(), logits)[0] for x in (actual, expected)]
    torch.testing.assert_close(*gradients, rtol=0, atol=0)


def test_deterministic_cli_seeds_before_loading_weights(monkeypatch):
    from secpo import training_cli as cli

    events = []
    def seed(value, *, deterministic):
        events.append((value, deterministic))

    def load(config):
        assert config.deterministic and config.use_cpu
        events.append("tokenizer")
        raise RuntimeError("stop before model load")

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(cli, "set_seed", seed)
    monkeypatch.setattr(cli, "_load_tokenizer", load)
    with pytest.raises(RuntimeError, match="stop before model"):
        cli.main(["--config", str(CONFIGS / "train_qwen36_27b_offline.json"), "--deterministic", "--use-cpu"])
    assert events == [(42, True), "tokenizer"]
    assert cli.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_model_parallel_placement_is_opt_in_and_never_offloads(monkeypatch):
    from dataclasses import replace
    from secpo import training_cli as cli

    cfg = replace(load_training_config(CONFIGS / "train_qwen36_27b_offline.json"), model_parallel_gib=54)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 2)
    load = Mock(return_value=cli.torch.nn.Linear(1, 1, device="cpu"))
    monkeypatch.setattr(cli.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="one process"):
        cli._load_policy(cfg)
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(ValueError, match="one process"):
        cli._load_policy(replace(cfg, use_cpu=True))
    from transformers.modeling_layers import GradientCheckpointingLayer
    monkeypatch.setattr(GradientCheckpointingLayer, "__call__", lambda *args: None)
    with pytest.raises(ValueError, match="sharded checkpointing"):
        cli._load_policy(cfg)
    load.assert_not_called()
    with pytest.raises(ValueError, match="all weights on CUDA"):
        cli._load_policy(replace(cfg, gradient_checkpointing=False))
    assert load.call_args.kwargs["device_map"] == "balanced"
    assert load.call_args.kwargs["max_memory"] == {0: 54 * 2**30, 1: 54 * 2**30}


def test_bf16_cpu_recipe_is_explicit(tmp_path):
    from dataclasses import replace
    from secpo.training_cli import _build_training_arguments

    config = load_training_config(CONFIGS / "train_qwen36_27b_offline.json")
    assert not config.use_cpu
    args = _build_training_arguments(replace(config, use_cpu=True, output_dir=str(tmp_path)))
    assert args.use_cpu and args.bf16 and args.device.type == "cpu"
    key = "activation_checkpointing" if hasattr(args, "activation_checkpointing") else "gradient_checkpointing"
    assert getattr(args, key) and getattr(args, key + "_kwargs") == {"use_reentrant": True}
