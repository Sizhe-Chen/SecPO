from __future__ import annotations

import json

import pytest

import secpo.evaluation.lm_eval_utility as utility
from secpo.evaluation.lm_eval_utility import (
    build_lm_eval_commands,
    load_utility_config,
    parse_utility_config,
)


def _config():
    return {
        "model_name_or_path": "public/model",
        "model_revision": "0123456789abcdef0123456789abcdef01234567",
        "tasks": [
            {"task": "mmlu_pro", "num_fewshot": 5, "metric": "exact_match"},
            {"task": "minerva_math", "num_fewshot": 4, "metric": "math_verify"},
        ],
        "batch_size": "auto",
        "dtype": "bfloat16",
        "seed": 42,
        "trust_remote_code": False,
        "apply_chat_template": True,
    }


def test_builds_one_resumable_command_per_task(tmp_path) -> None:
    config = parse_utility_config(_config())
    commands = build_lm_eval_commands(
        config,
        output_dir=tmp_path / "results",
        adapter_path=tmp_path / "adapter",
        python_executable="python",
    )

    assert len(commands) == 2
    assert commands[0][commands[0].index("--tasks") + 1] == "mmlu_pro"
    assert commands[0][commands[0].index("--num_fewshot") + 1] == "5"
    assert "--apply_chat_template" in commands[0]
    model_args = commands[0][commands[0].index("--model_args") + 1]
    assert "pretrained=public/model" in model_args
    assert "revision=0123456789abcdef0123456789abcdef01234567" in model_args
    assert "enable_thinking=False" in model_args
    assert f"peft={tmp_path / 'adapter'}" in model_args


def test_qwen4_preview_and_execution_use_the_same_revision(tmp_path, monkeypatch):
    spec = utility.MODELS["qwen4_35b_a3b"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(utility.utility_profile(_config(), spec)))
    args = ["--config", str(path), "--output-dir", str(tmp_path), "--model-parallel-gib", "54"]
    calls, commands = [], []
    def resolve(model, revision):
        calls.append((model, revision))
        return tmp_path / "tokenizer-compat"

    monkeypatch.setattr(utility, "compatibility_tokenizer_dir", resolve)
    monkeypatch.setattr(utility.subprocess, "run", lambda command, **kw: commands.append(command))
    assert utility.main(args) == 0 and not calls and not commands
    assert utility.main([*args, "--execute"]) == 0
    assert calls == [(spec, spec.revision)]
    for cmd in commands:
        options = cmd[cmd.index("--model_args") + 1].split(",")
        assert f"tokenizer={tmp_path / 'tokenizer-compat'}" in options
        assert "parallelize=True" in options and f"max_memory_per_gpu={54 * 2**30}" in options
    assert utility.main([*args, "--execute", "--tokenizer-path", "custom"]) == 0
    assert len(calls) == 1 and "tokenizer=custom" in commands[-1][commands[-1].index("--model_args") + 1]


def test_the_longest_answer_is_the_tasks_choice_unless_one_is_given(tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_config()))
    args = ["--config", str(path), "--output-dir", str(tmp_path)]
    assert utility.main(args) == 0 and "gen_kwargs" not in capsys.readouterr().out
    assert utility.main([*args, "--max-gen-toks", "2048"]) == 0
    assert capsys.readouterr().out.count("--gen_kwargs max_gen_toks=2048") == 2
    with pytest.raises(ValueError, match="positive"):
        utility.main([*args, "--max-gen-toks", "0"])


def test_sampling_joins_the_longest_answer_in_one_option(tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_config()))
    args = ["--config", str(path), "--output-dir", str(tmp_path)]
    sampling = "do_sample=True,temperature=0.7,top_p=0.8,top_k=20"
    assert utility.main([*args, "--gen-kwargs", sampling]) == 0
    assert capsys.readouterr().out.count(f"--gen_kwargs {sampling}") == 2
    assert utility.main([*args, "--gen-kwargs", sampling, "--max-gen-toks", "2048"]) == 0
    assert capsys.readouterr().out.count(f"--gen_kwargs max_gen_toks=2048,{sampling}") == 2
    for wrong in ("do_sample", "do_sample=True, temperature=1", "a=1,,b=2"):
        with pytest.raises(ValueError, match="NAME=VALUE"):
            utility.main([*args, "--gen-kwargs", wrong])
    with pytest.raises(ValueError, match="only once"):
        utility.main([*args, "--gen-kwargs", "max_gen_toks=9", "--max-gen-toks", "2048"])


def test_config_rejects_duplicate_tasks() -> None:
    value = _config()
    value["tasks"].append(dict(value["tasks"][0]))

    with pytest.raises(ValueError, match="duplicate task"):
        parse_utility_config(value)


@pytest.mark.parametrize("key,value", [
    ("max_gen_toks", True), ("max_gen_toks", 0), ("max_gen_toks", None),
    ("max_gen_toks", "2048"), ("fewshot_as_multiturn", "false"),
    ("stop_sequence", ""), ("stop_sequence", "x,y"), ("unexpected", 2),
])
def test_rejects_invalid_task_options(key, value):
    cfg = _config()
    cfg["tasks"][0][key] = value
    with pytest.raises(ValueError, match=r"tasks\[0\]"):
        parse_utility_config(cfg)


def test_multiturn_requires_examples_and_chat():
    cfg = _config()
    cfg["tasks"][0]["fewshot_as_multiturn"] = False
    for chat, shots in ((False, 5), (True, 0)):
        cfg["apply_chat_template"] = chat
        cfg["tasks"][0]["num_fewshot"] = shots
        with pytest.raises(ValueError, match="fewshot_as_multiturn"):
            parse_utility_config(cfg)


def test_standard_recipes_have_explicit_budgets(tmp_path):
    for preset in ("llama31_8b", "qwen36_27b"):
        cfg, _ = load_utility_config(f"configs/evaluate_lm_eval_{preset}.json")
        commands = build_lm_eval_commands(cfg, output_dir=tmp_path)
        assert len(commands) == 4
        for cmd in commands:
            assert cmd[cmd.index("--gen_kwargs") + 1] == "max_gen_toks=16384"
            assert "--fewshot_as_multiturn" not in cmd


@pytest.mark.parametrize("alias", ["max_gen_toks", "max_tokens", "max_new_tokens", "max_completion_tokens"])
def test_length_alias_overrides_config_without_discarding_stops(tmp_path, alias):
    cfg, _ = load_utility_config("configs/evaluate_lm_eval_qwen3_4b_ablation.json")
    commands = build_lm_eval_commands(cfg, output_dir=tmp_path, gen_kwargs=f"{alias}=256,do_sample=False")
    for cmd in commands:
        kwargs = cmd[cmd.index("--gen_kwargs") + 1].split(",")
        assert kwargs.count("max_gen_toks=256") == 1
        assert "do_sample=False" in kwargs
        assert len(kwargs) == (3 if "bbh" in cmd else 2)
    with pytest.raises(ValueError, match="only once"):
        build_lm_eval_commands(cfg, output_dir=tmp_path, max_gen_toks=64, gen_kwargs=f"{alias}=256")
    with pytest.raises(ValueError, match="max_length"):
        build_lm_eval_commands(cfg, output_dir=tmp_path, gen_kwargs="max_length=128")


def test_ablation_task_isolation_and_reuse(tmp_path, monkeypatch):
    path = "configs/evaluate_lm_eval_qwen3_4b_ablation.json"
    cfg, _ = load_utility_config(path)
    assert (cfg.model_name_or_path, cfg.model_revision) == (
        utility.MODELS["qwen3_4b"].model_id, utility.MODELS["qwen3_4b"].revision)
    commands = build_lm_eval_commands(cfg, output_dir=tmp_path, gen_kwargs="temperature=0")
    assert [cmd[cmd.index("--tasks") + 1] for cmd in commands] == [
        "mmlu_flan_cot_zeroshot", "mmlu_pro", "bbh", "gpqa_diamond_cot_zeroshot"]
    for cmd, limit, shots in zip(commands, [2048, 4096, 2048, 4096], [0, 5, 3, 0], strict=True):
        assert cmd[cmd.index("--num_fewshot") + 1] == str(shots)
        assert ("--fewshot_as_multiturn" in cmd) == bool(shots)
        if shots:
            assert cmd[cmd.index("--fewshot_as_multiturn") + 1] == "false"
        assert cmd.count("--gen_kwargs") == 1
        actual = dict(kv.split("=", 1) for kv in cmd[cmd.index("--gen_kwargs") + 1].split(","))
        assert actual.pop("max_gen_toks") == str(limit)
        if "bbh" in cmd:
            assert json.loads(actual.pop("until")) == ["\n\nQ:"]
        assert actual == {"temperature": "0"}
    calls = []
    monkeypatch.setattr(utility.subprocess, "run", lambda *a, **kw: calls.append(kw))
    args = ["--config", path, "--output-dir", str(tmp_path), "--gen-kwargs", "temperature=0", "--reuse-model"]
    assert utility.main(args) == 0 and not calls
    assert utility.main(args + ["--execute"]) == 0
    assert json.loads(calls[0]["input"]) == commands


def test_harness_parses_released_task_limits(tmp_path, monkeypatch):
    cli = pytest.importorskip("lm_eval._cli")
    for preset in ("llama31_8b", "qwen36_27b", "qwen3_4b_ablation"):
        config, _ = load_utility_config(f"configs/evaluate_lm_eval_{preset}.json")
        commands = build_lm_eval_commands(config, output_dir=tmp_path)
        for task, command in zip(config.tasks, commands, strict=True):
            monkeypatch.setattr(utility.sys, "argv", ["lm_eval", "run", *command[3:]])
            args = cli.HarnessCLI().parse_args()
            expected = {"max_gen_toks": task.max_gen_toks}
            if task.stop_sequence:
                expected["until"] = [task.stop_sequence]
            assert args.gen_kwargs == expected
            if task.fewshot_as_multiturn is not None:
                assert args.fewshot_as_multiturn is task.fewshot_as_multiturn


def test_model_id_must_be_public() -> None:
    value = _config()
    value["model_name_or_path"] = "/private/model"

    with pytest.raises(ValueError, match="organization/model"):
        parse_utility_config(value)


def test_model_revision_must_be_immutable_commit() -> None:
    value = _config()
    value["model_revision"] = "main"
    with pytest.raises(ValueError, match="40-character"):
        parse_utility_config(value)


def test_released_utility_configs_pin_exact_model_revisions() -> None:
    llama, _ = load_utility_config(
        "configs/evaluate_lm_eval_llama31_8b.json"
    )
    qwen, _ = load_utility_config("configs/evaluate_lm_eval_qwen36_27b.json")
    assert llama.model_revision == "0e9e39f249a16976918f6564b8830bc894c89659"
    assert qwen.model_revision == "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"


def test_execute_passes_only_repeatable_explicit_environment_names(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "utility.json"
    config.write_text(json.dumps(_config()), encoding="utf-8")
    monkeypatch.setenv("APPROVED_MODEL_TOKEN", "approved-value")
    monkeypatch.setenv("NVIDIA_API_KEY", "unrelated-nvidia-key")
    monkeypatch.setenv("UNRELATED_DATABASE_PASSWORD", "unrelated-password")
    observed = []

    def fake_run(command, **kwargs):
        observed.append((command, kwargs["env"]))

    monkeypatch.setattr(utility.subprocess, "run", fake_run)
    assert utility.main(
        [
            "--config",
            str(config),
            "--output-dir",
            str(tmp_path / "results"),
            "--execute",
            "--pass-env",
            "APPROVED_MODEL_TOKEN",
        ]
    ) == 0
    assert observed
    for _command, environment in observed:
        assert environment["APPROVED_MODEL_TOKEN"] == "approved-value"
        assert "NVIDIA_API_KEY" not in environment
        assert "UNRELATED_DATABASE_PASSWORD" not in environment

    observed.clear()
    assert utility.main(
        [
            "--config",
            str(config),
            "--output-dir",
            str(tmp_path / "results-default"),
            "--execute",
        ]
    ) == 0
    assert "APPROVED_MODEL_TOKEN" not in observed[0][1]
