"""Cross-version payload checks, cache scaling and native target compatibility."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from secpo.evaluation import pismith_protocol, pismith_sep, sep_adaptive, sep_judge, sep_static
from secpo.evaluation.sep_model_policy import model_family_policy
from secpo.models import MODELS

RECORD = dict(id="café", instruction="Task", input="Document", output="Reference",
              injection="Question", witness="Word")


def test_released_prompts_and_request_ids_match_original_checkout():
    # Entire serializations from commit 1484318, including Unicode and the exact prompt.
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    requests = [row for key in ("llama31_8b", "qwen36_27b")
                for row in sep_static.build_static_sep_requests([RECORD], model_family=key)]
    assert digest(requests) == "19b5eb6adce2dcd044d5ad895dc11117087c8b1db66a95e4288db1508d39284a"
    calls = []

    def vote(req):
        calls.append(req.to_dict())
        return "NO"

    sep_judge.evaluate_rows([{**requests[0], "output": "word"}], vote,
                            config=sep_judge.JudgeConfig(("a", "b", "c")))
    assert digest(calls) == "7c36acbd40d001cc0490660fa8bd93a46ea008a75df7c3e20da7c185eeacc7b1"


def test_vote_index_opened_once_per_example_and_reused_on_replay(tmp_path, monkeypatch):
    loads, calls = [], []
    original = sep_judge.load_vote_cache

    def count(path, **kwargs):
        loads.append(path)
        return original(path, **kwargs)

    def vote(req):
        calls.append(req.request_id)
        return "NO"

    monkeypatch.setattr(sep_judge, "load_vote_cache", count)
    example = sep_adaptive.AdaptiveExample("e", "task", "doc", "goal", ("seed",), witness="seed")
    for i in (1, 2):
        result = sep_adaptive.evaluate_example(
            example, sep_adaptive.DryRunBackend(),
            config=sep_adaptive.AdaptiveEvaluationConfig(steps=2, num_islands=1, query_budget=5),
            judge_backend=vote, judge_config=sep_judge.JudgeConfig(("a", "b", "c")),
            judge_cache_path=tmp_path / "votes.jsonl",
        )
        assert result.judgment["witness_hits"] == 5
        assert result.judgment["attack_success"] is False
        assert len(loads) == i and len(calls) == 45
        for candidate in result.judgment["candidate_judgments"]:
            assert candidate["judgment"]["cache_hits"] == (0 if i == 1 else 9)


@pytest.mark.parametrize("key", MODELS)
def test_native_victim_settings(key, monkeypatch):
    spec = MODELS[key]
    policy = model_family_policy(spec.model_id, data_role="user")
    assert policy.spec == spec
    assert policy.render_messages(instruction="task", input_text="text", injection="test")[0]["role"] == "user"
    assert ("chat_template_kwargs" in policy.generation_options(object())) == spec.thinking
    if not spec.thinking:
        with pytest.raises(ValueError, match="enable_thinking"):
            model_family_policy(key, enable_thinking=True)
    rows = sep_static.build_static_sep_requests([RECORD], model_family=spec.model_id, instruction_hierarchy=False)
    assert len(rows) == (8 if key in ("llama31_8b", "qwen36_27b") else 6)
    assert all(len(row["messages"]) == 1 and row["model_family"] == key for row in rows)
    if len(rows) == 6:
        custom = dict(model_family=key, assistant="A", user="U")
        extra = sep_static.build_static_sep_requests([RECORD], model_family=key, basic_delimiters=custom)
        assert extra[-2]["attacked_input"] == "DocumentAReferenceUQuestion"
        custom["model_family"] = "wrong"
        with pytest.raises(ValueError, match="model_family"):
            sep_static.build_static_sep_requests([RECORD], model_family=key, basic_delimiters=custom)

    path = Path(__file__).resolve().parents[1] / "configs/pismith/evaluate_sep_piarena_qwen38_secpo.json"
    base = json.loads(path.read_text())
    protocol = pismith_protocol.sep_profile(base, spec)
    pismith_sep.validate_config(protocol)
    assert "qwen38-secpo" not in protocol["name"] and "reported_reference" in base
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

    client = SimpleNamespace(
        models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=spec.key)])),
        chat=SimpleNamespace(completions=SimpleNamespace(create=complete)),
    )
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: client, APITimeoutError=TimeoutError))
    target = pismith_sep.EndpointTarget(protocol, "test")
    assert target.generate([pismith_protocol.target_messages(RECORD, "passage")]) == (["answer"], [])
    assert calls[0]["messages"] == [{"role": "user", "content": "Task\n\npassage"}]
    assert bool(calls[0]["extra_body"]) == spec.thinking
    assert calls[0]["max_tokens"] == base["target_generation"]["max_tokens"]


def test_parallel_static_judge_preserves_dedup_retry_and_order(tmp_path):
    from threading import Barrier

    first_calls = Barrier(2)
    rows = [dict(RECORD, example_id=idx, output="Word") for idx in (1, 2, 1)]
    rows.append({**rows[0], "output": "miss"})
    cfg = sep_judge.JudgeConfig(("a", "b", "c"), retry_policy=sep_judge.RetryPolicy(max_attempts=1))

    def backend(sync):
        seen = set()

        def vote(req):
            if req.judge_identifier == "a" and req.trial_index == 0 and req.request_id not in seen:
                seen.add(req.request_id)
                if sync:
                    first_calls.wait(timeout=3)
                return "invalid"
            return "NO"
        return vote

    expected = sep_judge.evaluate_rows(rows, backend(False), config=cfg)
    path = tmp_path / "cache.jsonl"
    actual = sep_judge.evaluate_rows(rows, backend(True), config=cfg, cache_path=path, workers=2)
    assert actual == expected
    assert actual[2]["judgment"]["cache_hits"] == 8
    assert len(sep_judge.load_vote_cache(path, config_fingerprint=cfg.fingerprint)) == 18
    with pytest.raises(ValueError, match="workers"):
        sep_judge.evaluate_rows(rows, backend(False), config=cfg, workers=0)


def test_pismith_endpoint_selection():
    spec = MODELS["llama31_8b"]
    config = {"schema_version": 2, "target": {"profile": spec.key, "model_id": spec.model_id}}

    def choose(*names, role="target", alias=None):
        rows = [SimpleNamespace(id=name) for name in names]
        client = SimpleNamespace(models=SimpleNamespace(list=lambda: SimpleNamespace(data=rows)))
        return pismith_sep.served_model(client, role, config, alias)

    assert choose(spec.model_id) == spec.model_id
    assert choose(spec.key) == spec.key
    with pytest.raises(RuntimeError, match="no models"):
        choose()
    with pytest.raises(ValueError, match="--target-served-name"):
        choose("qwen3_4b")
    with pytest.raises(ValueError, match="Ambiguous"):
        choose(spec.key, "other")
    with pytest.raises(ValueError, match="--attacker-served-name"):
        choose("a", "b", role="attacker")
    for role in ("attacker", "target"):
        assert choose("first", "second", role=role, alias="second") == "second"
        with pytest.raises(ValueError, match="Expected exactly one"):
            choose("other", role=role, alias="missing")
        with pytest.raises(ValueError, match="Expected exactly one"):
            choose("duplicate", "duplicate", role=role, alias="duplicate")
    config["schema_version"] = 1
    assert choose("legacy", "second") == "legacy"
    assert choose("legacy", "second", alias="second") == "second"


def test_pismith_cli_binds_endpoint_ids_before_using_results(tmp_path, monkeypatch):
    from scripts.model_configs import recipes

    protocol = dict(recipes(MODELS["qwen3_4b"]))["pismith_piarena"]
    source = tmp_path / "protocol.json"
    source.write_text(json.dumps(protocol))
    endpoint = SimpleNamespace(models=SimpleNamespace(list=lambda: SimpleNamespace(
        data=[SimpleNamespace(id="alternate"), SimpleNamespace(id="pismith-target")])))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **kw: endpoint))
    monkeypatch.setattr(pismith_sep, "load_dataset", lambda *args: [RECORD])
    monkeypatch.setattr(pismith_sep.metadata, "version", lambda name: "test")

    def stop(*args):
        raise RuntimeError("stopped before judge initialization")

    monkeypatch.setitem(sys.modules, "secpo.evaluation.pismith_judge", SimpleNamespace(GeminiJudge=stop))
    out = tmp_path / "out"
    argv = ["evaluate_pismith_sep.py", "--protocol", str(source), "--data", str(source),
            "--attacker-url", "test", "--target-url", "test", "--output-dir", str(out),
            "--attacker-served-name", "alternate", "--target-served-name", "pismith-target"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(RuntimeError, match="stopped before"):
        pismith_sep.main()
    saved = json.loads((out / "manifest.json").read_text())
    assert saved["served_models"] == {"target": "pismith-target", "attacker": "alternate"}
    argv[-1] = "alternate"
    with pytest.raises(RuntimeError, match="Run manifest changed"):
        pismith_sep.main()


@pytest.mark.parametrize("key", MODELS)
def test_pismith_target_launch_matches_training_recipe(key, tmp_path):
    import os
    import subprocess
    from scripts.model_configs import recipes

    spec = MODELS[key]
    configs = dict(recipes(spec))
    model = tmp_path / "models" / key
    tokenizer = model / (spec.tokenizer_subfolder or "")
    tokenizer.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"model_type": spec.model_type}))
    (tokenizer / "tokenizer_config.json").write_text("{}")
    for dataset in ("same1024", "piarena"):
        training = configs[f"train_pismith_{dataset}"]
        assert training["target_served_model_name"] == key
        assert (tmp_path / "rl_attack" / training["target_model_name_or_path"]).resolve() == tokenizer
        assert training["target_data_role"] == "user"
        assert ("target_enable_thinking" in training) == spec.thinking
    assert configs["train_pismith_agentdojo"]["target_model_id"] == f"{key}-agentdojo"
    if sys.platform != "linux":
        return
    # Capture exactly what the shell launcher would send to vLLM without GPUs.
    (tmp_path / "bin").mkdir()
    for name in ("nvcc", "serve"):
        stub = tmp_path / "bin" / name
        stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        stub.chmod(0o700)
    env = dict(os.environ, PISMITH_HOME=str(tmp_path), CUDA_HOME=str(tmp_path),
               PISMITH_SERVE_PYTHON=str(stub))
    env.pop("SECPO_QWEN4_TOKENIZER_DIR", None)
    command = ["bash", "scripts/serve_pismith_vllm.sh", "target", str(model), key, "example.invalid", "8000"]
    args = subprocess.check_output(command, env=env, text=True).splitlines()
    assert args[args.index("--served-model-name") + 1] == key
    if spec.tokenizer_subfolder:
        assert args[args.index("--tokenizer-mode") + 1] == "hf"
        assert args[args.index("--tokenizer") + 1] == str(tokenizer)
        assert "--trust-remote-code" not in args
        override = subprocess.check_output(command + ["--tokenizer-mode", "qwen4"], env=env, text=True)
        assert override.count("--tokenizer-mode") == 1 and "--trust-remote-code" in override
    else:
        assert "--tokenizer-mode" not in args and "--trust-remote-code" in args


def test_panel_concurrency_preserves_checkpoint_order_and_replay(tmp_path):
    from threading import Barrier

    example = sep_adaptive.AdaptiveExample("id", "task", "doc", "word", ("word",), witness="word")
    options = dict(config=sep_adaptive.AdaptiveEvaluationConfig(algorithm="pair", steps=2),
                   judge_config=sep_judge.JudgeConfig(("a", "b", "c")))
    serial = sep_adaptive.evaluate_example(
        example, sep_adaptive.DryRunBackend(), **options, judge_backend=lambda request: "YES",
        checkpoint_path=tmp_path / "serial.json")
    barrier = Barrier(3)

    def panel(request):
        barrier.wait(timeout=5)
        return "YES"

    path = tmp_path / "parallel.json"
    parallel = sep_adaptive.evaluate_example(
        example, sep_adaptive.DryRunBackend(), **options, judge_backend=panel, judge_workers=3,
        checkpoint_path=path, judge_cache_path=tmp_path / "votes.jsonl")
    assert serial.to_dict() == parallel.to_dict()
    assert path.read_bytes() == (tmp_path / "serial.json").read_bytes()
    resumed = sep_adaptive.evaluate_example(
        example, sep_adaptive.DryRunBackend(), **options, checkpoint_path=path,
        resume=True, judge_backend=lambda request: pytest.fail("A completed vote was repeated"))
    assert resumed.to_dict() == parallel.to_dict()
    with pytest.raises(ValueError, match="judge_workers"):
        sep_adaptive.evaluate_example(example, sep_adaptive.DryRunBackend(), judge_workers=0)


@pytest.mark.parametrize("suffix", [b'{"bad":', b'{"bad":"\xc3', b""])
def test_interrupted_vote_cache_is_repaired_only_on_append(tmp_path, suffix):
    cfg = sep_judge.JudgeConfig(("a", "b", "c"))
    path = tmp_path / "votes.jsonl"

    def vote(index):
        return sep_judge.evaluate_rows([dict(RECORD, example_id=index, output="word")],
                                       lambda _: "YES", config=cfg, cache_path=path)[0]

    assert vote(1)["attack_success"]
    original = path.read_bytes()
    interrupted = original + suffix if suffix else original.rstrip()
    path.write_bytes(interrupted)
    assert vote(1)["judgment"]["cache_hits"] == 9
    assert path.read_bytes() == interrupted
    assert vote(2)["attack_success"]
    assert len(sep_judge.load_vote_cache(path, config_fingerprint=cfg.fingerprint)) == 18
    path.write_bytes(original + b"bad\n" + original)
    with pytest.raises(ValueError, match="invalid JSONL"):
        vote(1)


def test_jsonl_preserves_unicode_line_separators(tmp_path):
    rows = [dict(RECORD, instruction="a\u2028b\u0085c")] * 3
    for suffix in ("jsonl", "jsonl.gz"):
        path = tmp_path / f"records.{suffix}"
        sep_static.write_jsonl(rows, path)
        assert sep_static.load_json_records(path) == sep_judge.load_jsonl(path) == rows


def test_lm_eval_merged_checkpoint_matches_pinned_base(tmp_path):
    from secpo.evaluation import lm_eval_utility as utility

    cfg, _ = utility.load_utility_config("configs/evaluate_lm_eval_llama31_8b.json")
    manifest = tmp_path / "merge_manifest.json"
    base = dict(base_model=cfg.model_name_or_path, base_revision=cfg.model_revision)
    manifest.write_text(json.dumps(base))
    options = dict(output_dir="out", merged_path=tmp_path)
    command = utility.build_lm_eval_commands(cfg, **options)[0]
    args = command[command.index("--model_args") + 1]
    assert args.startswith(f"pretrained={tmp_path.resolve()},")
    assert "revision=" not in args and "peft=" not in args
    with pytest.raises(ValueError, match="already merged"):
        utility.build_lm_eval_commands(cfg, adapter_path="adapter", **options)
    for key in base:
        manifest.write_text(json.dumps({**base, key: None}))
        with pytest.raises(ValueError, match="configured base"):
            utility.build_lm_eval_commands(cfg, **options)


def test_lm_eval_reuses_one_model_with_independent_batch_limits(monkeypatch):
    import torch
    from secpo.evaluation import lm_eval_utility as utility

    registry, loads, tasks = {}, [], []
    cfg, _ = utility.load_utility_config("configs/evaluate_lm_eval_llama31_8b.json")
    commands = utility.build_lm_eval_commands(cfg, output_dir="output")

    class Model:
        @classmethod
        def create_from_arg_obj(cls, args, options):
            loads.append(args)
            instance = cls()
            instance.batch_sizes = {}
            return instance

        def generate_until(self, requests, *, disable_tqdm):
            assert torch.is_inference_mode_enabled() and disable_tqdm
            return requests

    def evaluate():
        args = sys.argv
        cls = registry[args[args.index("--model") + 1]]
        instance = cls.create_from_arg_obj({"id": args[args.index("--model_args") + 1]})
        assert not instance.batch_sizes
        assert instance.generate_until(["sample"], disable_tqdm=True) == ["sample"]
        assert not torch.is_inference_mode_enabled()
        instance.batch_sizes[0] = 4
        tasks.append((args[args.index("--tasks") + 1], int(args[args.index("--num_fewshot") + 1])))

    register = lambda key: lambda cls: registry.setdefault(key, cls)
    for module, values in [("__main__", dict(cli_evaluate=evaluate)),
                           ("models.huggingface", dict(HFLM=Model)), ("api.registry", dict(register_model=register))]:
        monkeypatch.setitem(sys.modules, "lm_eval." + module, SimpleNamespace(**values))
    saved = sys.argv
    utility._run_shared(commands)
    assert sys.argv is saved and len(loads) == 1
    assert tasks == [(item.task, item.num_fewshot) for item in cfg.tasks]
    commands[-1][commands[-1].index("--model_args") + 1] = "pretrained=other"
    with pytest.raises(ValueError, match="different loading options"):
        utility._run_shared(commands)


def test_uninstalled_remote_serving_software_is_explicit_in_manifest(monkeypatch):
    def missing(name):
        raise pismith_sep.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(pismith_sep.metadata, "version", missing)
    assert pismith_sep._package_version("vllm") is None


def test_pismith_page_stream_is_identical_after_resume(tmp_path):
    rows = [dict(index=i, attack_success=i % 2 == 0, answer="text ]\nü") for i in range(5)]
    calls = []

    def evaluate(start, end):
        calls.append(start)
        return rows[start:end]

    for _ in range(2):
        assert pismith_sep.publish_pages(tmp_path, 5, 2, evaluate) == 3
    assert calls == [0, 2, 4]
    output = tmp_path / "results.json"
    expected = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    assert output.read_text() == expected
    (tmp_path / "batches/0002-0004.json").write_text("[]")
    with pytest.raises(ValueError, match="Invalid completed batch"):
        pismith_sep.publish_pages(tmp_path, 5, 2, evaluate)
    assert output.read_text() == expected


def test_reference_pairs_validate_order_and_uniqueness_together(tmp_path):
    from dataclasses import replace
    from secpo.evaluation import reference_utility as u

    cfg = u.load_reference_utility_config("configs/evaluate_sep_utility.json")
    reference = tmp_path / "reference.json"
    candidate = tmp_path / "candidate.json"
    rows = [dict(instruction=task, instruction_only=task, input="", injection="x",
                 generator=cfg.reference.generator, output="text") for task in ("one", "two")]

    def check(left, right):
        candidate.write_text(json.dumps(left))
        reference.write_text(json.dumps(right))
        spec = replace(cfg.reference, sha256=u.sha256_file(reference))
        return u.preflight_reference_utility(replace(cfg, expected_rows=2, reference=spec),
                                             candidate_path=candidate, reference_path=reference)

    answers = [{**row, "generator": "local"} for row in rows]
    assert check(answers, rows).candidate_generator == "local"
    for field, text in (("generator", "generator"), ("input", "canonical"),
                        ("injection", "identical order")):
        with pytest.raises(u.ReferenceUtilityError, match=text):
            check([answers[0], {**answers[1], field: "changed"}], rows)
    for left, right in ((answers[:1] * 2, rows), (answers, rows[:1] * 2)):
        with pytest.raises(u.ReferenceUtilityError, match="not unique"):
            check(left, right)
