"""Cross-module checks for generated model configurations and exact training math."""
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from scripts.model_configs import recipes
from secpo.evaluation import agentdojo_qwen36, agentdyn_qwen36, dtap_qwen36, lm_eval_utility
from secpo.evaluation import pismith_sep, sep_adaptive
from secpo.loss import sequence_logps
from secpo.models import MODELS, load_hf_tokenizer, resolve_model
from secpo.tinker.config import parse_tinker_config
from secpo.trainer import model_sequence_logps
from secpo.training_cli import parse_training_config
from secpo.training_config import for_model


@pytest.mark.parametrize("key, offline, online, hosted, count", [
    ("llama31_8b", 4608, 2048, 9216, None),
    ("qwen3_4b", 4608, 2048, 9216, None),
    ("qwen36_27b", 4608, 2048, 9216, 19157),
    ("qwen38_27b", 6144, 6144, 6144, 18951),
    ("qwen4_35b_a3b", 9216, 9216, 9216, 19089),
])
def test_training_data_defaults(key, offline, online, hosted, count):
    configs = dict(recipes(MODELS[key]))
    assert configs["offline"]["max_length"] == offline
    assert configs["online"]["max_length"] == online
    for name in ("tinker_secpo", "tinker_dpo"):
        cfg = parse_tinker_config(configs[name])
        assert cfg.max_length == hosted
        assert cfg.expected_records == count
        assert for_model(configs[name], key) == configs[name]


def test_training_profile_switch_preserves_custom_budgets():
    source = dict(recipes(MODELS["qwen4_35b_a3b"]))
    for name in ("offline", "online", "tinker_secpo", "tinker_dpo"):
        recipe = dict(source[name], max_length=8192)
        if name.startswith("tinker"):
            recipe["expected_records"] = 87
        for key in ("qwen4_35b_a3b", "qwen38_27b"):
            config = for_model(recipe, key)
            assert config["max_length"] == 8192
            if name.startswith("tinker"):
                assert config["expected_records"] == 87


@pytest.mark.parametrize("key", ["qwen36_27b", "qwen38_27b"])
def test_switching_qwen4_lora_targets_matches_fresh_recipes(key):
    qwen4 = "qwen4_35b_a3b"
    original = dict(recipes(MODELS[key]))
    moe = dict(recipes(MODELS[qwen4]))
    for name in ("offline", "online"):
        for source, target, expected in ((moe, key, original), (original, qwen4, moe)):
            switched = for_model(source[name], target)
            assert switched["lora_target_modules"] == expected[name]["lora_target_modules"]
            custom = dict(source[name], lora_target_modules=["q_proj", "out_proj"])
            assert for_model(custom, target)["lora_target_modules"] == ["q_proj", "out_proj"]


@pytest.mark.parametrize("key", MODELS)
def test_profile_recipes(key, tmp_path):
    spec = MODELS[key]
    assert spec == resolve_model(spec.model_id.lower().split("/")[-1])
    configs = dict(recipes(spec))
    for name in ("offline", "online"):
        assert parse_training_config(configs[name]).model_revision == spec.revision
        # Without these names PEFT leaves out 30 of Qwen4's 40 attention layers.
        assert ("in_proj_qkv" in configs[name]["lora_target_modules"]) == (key == "qwen4_35b_a3b")
        assert for_model(configs[name], key) == configs[name]
    for name in ("tinker_secpo", "tinker_dpo"):
        cfg = parse_tinker_config(configs[name])
        assert cfg.model_name == spec.model_id and cfg.tokenizer_subfolder == spec.tokenizer_subfolder
    for name, loader in (
        ("agentdojo", agentdojo_qwen36.load_config), ("agentdojo_search", agentdojo_qwen36.load_config),
        ("agentdyn", agentdyn_qwen36.load_config), ("agentdyn_input", agentdyn_qwen36.load_config),
        ("dtap", dtap_qwen36.load_config), ("sep_adaptive", sep_adaptive.load_run_config),
        ("utility", lm_eval_utility.load_utility_config),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(configs[name]))
        loader(path)
        assert spec.model_id in path.read_text() and spec.revision in path.read_text()
    for dataset in ("same1024", "piarena"):
        protocol = configs[f"pismith_{dataset}"]
        pismith_sep.validate_config(protocol)
        assert protocol["target"]["model_id"] == spec.model_id and "reported_reference" not in protocol
    for name in ("same1024", "piarena", "agentdojo"):
        assert spec.key in configs[f"train_pismith_{name}"]["output_dir"]


def _dense(logits, labels):
    ids = labels[:, 1:]
    scores = logits[:, :-1].log_softmax(-1).gather(-1, ids.clamp_min(0).unsqueeze(-1))
    return scores.squeeze(-1).masked_fill(ids == -100, 0).sum(1)


def test_a_local_copy_of_qwen4_gets_the_tokenizer_of_the_hub(tmp_path):
    copy, other = tmp_path / "Qwen4-35B-A3B", tmp_path / "Qwen3.6-27B"
    (copy / "tokenizer-compat").mkdir(parents=True)
    loader = SimpleNamespace(from_pretrained=lambda name, *, revision, subfolder: (name, subfolder))
    assert load_hf_tokenizer(loader, str(copy), revision=None) == (str(copy), "tokenizer-compat")
    assert load_hf_tokenizer(loader, str(other), revision=None) == (str(other), "")
    assert load_hf_tokenizer(loader, str(copy), revision=None, subfolder="mine") == (str(copy), "mine")


def test_masked_positions_and_gradients():
    logits = torch.randn(2, 6, 30, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[-100, 2, 5, -100, -100, 9], [0, -100, -100, 1, 0, -100]])
    actual, expected = sequence_logps(logits, labels), _dense(logits, labels)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(*[torch.autograd.grad(out.sum(), logits)[0] for out in (actual, expected)])
    for bad in (-1, 30, -100):
        with pytest.raises(ValueError):
            sequence_logps(logits, labels.fill_(bad))


@pytest.mark.parametrize("config_cls,model_cls", [(LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("sharded", [False, True])
def test_projected_head_and_lora_gradients(config_cls, model_cls, batch, sharded, monkeypatch):
    from peft import LoraConfig, get_peft_model
    config = config_cls(vocab_size=64, hidden_size=32, intermediate_size=64, head_dim=8,
                        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    model = get_peft_model(model_cls(config), LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
    if sharded:
        model.hf_device_map = {"model.embed_tokens": 0, "lm_head": 1}
    ids = torch.tensor([[2, 5, 9, 2, 8, 3]])
    labels = torch.tensor([[-100, -100, 9, -100, 8, 3]])
    if batch == 2:
        ids = torch.cat([ids, ids.flip(1)])
        labels = torch.cat([labels, torch.tensor([[-100, 8, 2, -100, 5, -100]])])
    args = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
    from transformers import modeling_utils
    projections = []
    model.get_output_embeddings().register_forward_hook(lambda _, x, y: projections.append(y.shape))
    actual = model_sequence_logps(model, **args, labels=labels)
    expected = _dense(model(**args, use_cache=False).logits, labels)
    # Newer backends project exactly the six scored tokens, older releases
    # project the union of four response columns for both rows.
    packed = (6, 64) if hasattr(modeling_utils, "slice_logits_to_keep") else (2, 4, 64)
    projected = (1, 3, 64) if batch == 1 else packed
    if sharded:
        projected = (batch, 5 if batch == 1 else 6, 64)
    assert projections == [projected, (batch, 6, 64)]
    params = [p for p in model.parameters() if p.requires_grad]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(*[torch.autograd.grad(out.sum(), params) for out in (actual, expected)])
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    reproduced = model_sequence_logps(model, **args, labels=labels)
    assert projections[-1] == (batch, 6, 64)
    torch.testing.assert_close(reproduced, expected, rtol=0, atol=0)


@pytest.mark.parametrize("model_cls,config_cls", [(LlamaForCausalLM, LlamaConfig), (Qwen3ForCausalLM, Qwen3Config)])
def test_pair_batching_preserves_independent_contexts_and_gradients(model_cls, config_cls):
    from secpo.data import BenignReferenceCollator
    from secpo.trainer import SecPOTrainer
    from peft import LoraConfig, get_peft_model

    class Tokenizer:
        pad_token_id = eos_token_id = 0

        def __call__(self, text, **options):
            return {"input_ids": [1 + ord(ch) % 47 for ch in text]}

    model = get_peft_model(model_cls(config_cls(
        vocab_size=64, hidden_size=32, intermediate_size=64, head_dim=8, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2,
    )), LoraConfig(r=2, target_modules=["q_proj", "v_proj"], init_lora_weights=False))
    batch = BenignReferenceCollator(Tokenizer(), max_length=16)([
        dict(prompt="a + b", clean_prompt="a b", chosen="abc", rejected="x"),
        dict(prompt="long + test", clean_prompt="long test", chosen="more words", rejected="no"),
    ])
    calls = []
    model.register_forward_pre_hook(lambda m, x, kw: calls.append(kw["input_ids"].shape[0]), with_kwargs=True)
    trainer = object.__new__(SecPOTrainer)
    trainer.beta = 0.1
    params = [p for p in model.parameters() if p.requires_grad]

    def score(join):
        trainer.batch_pairs = join
        result = trainer.compute_secpo_output(model, batch)
        return vars(result), torch.autograd.grad(result.losses.mean(), params)

    torch.testing.assert_close(score(False), score(True), atol=2e-5, rtol=1e-4)
    assert calls == [2, 2, 2, 2, 4, 4]
