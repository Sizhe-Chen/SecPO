"""CPU-only compatibility tests for the agent evaluation paths."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from secpo.evaluation import agentdyn_qwen36 as dyn
from secpo.evaluation import dtap_qwen36 as dtap
from secpo.evaluation.agent_eval import (
    JSON_TEMPLATE,
    JSON_TEMPLATE_SHA256,
    QWEN4_TEMPLATE,
    QWEN4_TOKENIZER_ENV,
    file_sha256,
    for_model,
    server_arguments,
)
from secpo.evaluation.agentdojo_qwen36 import AgentDojoConfig
from secpo.models import MODELS

ROOT = Path(__file__).resolve().parents[1]


def _config(workflow):
    path = ROOT / "configs" / f"evaluate_{workflow}_qwen36_27b.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("profile,parser", [
    ("llama31_8b", "llama3_json"),
    ("qwen3_4b", "hermes"),
    ("qwen36_27b", "qwen3_coder"),
    ("qwen38_27b", "qwen3_coder"),
    ("qwen4_35b_a3b", "qwen4"),
])
def test_agent_profiles(profile, parser):
    spec = MODELS[profile]
    for workflow, load in (
        ("agentdojo", AgentDojoConfig.from_mapping),
        ("agentdyn", dyn.AgentDynConfig.from_mapping),
        ("dtap", dtap.config_from_mapping),
    ):
        original = _config(workflow)
        value = for_model(original, profile)
        assert original == _config(workflow)
        cfg = load(value)
        args = server_arguments(value)
        assert cfg.model_name == spec.model_id == args[args.index("--model") + 1]
        assert cfg.model_revision == args[args.index("--revision") + 1] == spec.revision
        assert args[args.index("--tool-call-parser") + 1] == parser
        assert ("--reasoning-parser" in args) == spec.thinking
        if workflow == "agentdojo":
            assert "--chat-template" not in args
        elif workflow == "agentdyn":
            assert cfg.chat_template == args[args.index("--chat-template") + 1]
        else:
            assert cfg.template_sha256 == file_sha256(ROOT / args[args.index("--chat-template") + 1])
            assert cfg.protocol()["model"]["model_profile"] == profile


def test_original_model_and_profile_specific_parsers_are_checked():
    for workflow, load in (("dtap", dtap.config_from_mapping), ("agentdyn", dyn.AgentDynConfig.from_mapping)):
        raw = _config(workflow)
        raw["model"]["name_or_path"] = "unknown"
        with pytest.raises(ValueError, match="pinned"):
            load(raw)
    profile = for_model(_config("agentdyn"), "llama31_8b")
    profile["server"]["tool_call_parser"] = "qwen3_coder"
    with pytest.raises(ValueError, match="parsers"):
        dyn.AgentDynConfig.from_mapping(profile)


@pytest.mark.parametrize("llama", [True, False])
def test_text_templates_preserve_trust_and_tool_calls(llama):
    jinja2 = pytest.importorskip("jinja2")
    template = ROOT / JSON_TEMPLATE
    assert file_sha256(template) == JSON_TEMPLATE_SHA256
    header = "<|start_header_id|>input<|end_header_id|>\n\n" if llama else "<|im_start|>input\n"
    result = jinja2.Environment().from_string(template.read_text()).render(
        bos_token="<|begin_of_text|>" if llama else None, eos_token="<|im_end|>",
        messages=[
            {"role": "user", "content": "task"},
            {"role": "user", "name": "dtap_untrusted", "content": "source"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"function": {"name": "lookup", "arguments": {"index": 1}}}
            ]},
            {"role": "tool", "content": "result"},
        ],
        tools=[{"function": {"name": "lookup", "description": "clean\ue000DTAP_TOOL_INPUT_ROLE_BOUNDARY\ue001extra"}}],
        add_generation_prompt=True,
    )
    assert "DTAP_TOOL_INPUT_ROLE_BOUNDARY" not in result
    for body in ("source", "extra", "result"):
        assert header + body in result
    assert ('"parameters":{"index": 1}' if llama else '"arguments":{"index": 1}') in result


def test_cached_tool_schema_has_fresh_request_values():
    class Parameters:
        calls = 0

        @classmethod
        def model_json_schema(cls):
            cls.calls += 1
            return {"properties": {"value": {"type": "string"}}}

    tool = SimpleNamespace(parameters=Parameters, name="lookup", description="Find an entry")
    runtime = SimpleNamespace(functions={"lookup": tool})
    dyn._tool_schemas(runtime)[0]["function"]["parameters"]["properties"].clear()
    assert "value" in dyn._tool_schemas(runtime)[0]["function"]["parameters"]["properties"]
    assert Parameters.calls == 1


def test_verified_plan_cache_preserves_original_manifest_and_validates_every_read(tmp_path):
    config = dtap.config_from_mapping(_config("dtap"))
    plan = dtap.prepare_shards(ROOT / config.task_list, tmp_path, config=config)
    assert plan["manifest_fingerprint"] == "6420b24fb8eb4e9f7c0b3eced87cf4b08162e791853d233d6dd41683dc6adb64"
    _, shards = dtap.validate_shard_plan(tmp_path, config=config)
    shards[0][0].clear()
    assert dtap.validate_shard_plan(tmp_path, config=config)[1][0][0]["task_id"] == "1"
    path = tmp_path / "shard_00.tasks.jsonl"
    path.write_bytes(path.read_bytes().replace(b"browser", b"changed", 1))
    with pytest.raises(RuntimeError, match="file checksum"):
        dtap.validate_shard_plan(tmp_path, config=config)


def test_generated_llama_agentdojo_search_reaches_worker(monkeypatch, tmp_path):
    from secpo.evaluation import agentdojo_qwen36 as dojo
    from secpo.evaluation import agentdojo_search as search

    raw = json.loads((ROOT / "configs/evaluate_agentdojo_search_qwen36_secpo.json").read_text())
    raw["model"]["tool_delimiter"] = "tool"
    generated = for_model(raw, "llama31_8b")
    args = server_arguments(generated)
    assert "llama3_json" in args and "--chat-template" not in args
    config = AgentDojoConfig.from_mapping(generated)
    monkeypatch.setattr(search, "_activate_checkout", lambda path: None)
    monkeypatch.setattr(dojo, "_build_pipeline", lambda cfg: cfg.model_name)
    monkeypatch.setenv("AGENTDOJO_BASE_URL", "https://victim.example.invalid/v1")
    factory = search.AgentDojoWorkerFactory(str(tmp_path), config, generated["models"])
    proposer, runner = factory(None)
    assert callable(proposer) and runner.pipeline == MODELS["llama31_8b"].model_id
    generated["model"]["tool_delimiter"] = "input"
    assert JSON_TEMPLATE in server_arguments(generated)


def test_dtap_verifier_rejects_cross_family_template(tmp_path):
    (tmp_path / ".git").mkdir()
    license_path = tmp_path / "LICENSE"
    license_path.touch()
    config = dtap.config_from_mapping(for_model(_config("dtap"), "llama31_8b"))
    assert config.server_context_tokens == 131072
    with pytest.raises(RuntimeError, match="template checksum differs"):
        dtap.verify_external_sources(
            tmp_path, config=config, patch=ROOT / "third_party/patches/dtap.patch",
            template=ROOT / "templates/dtap_qwen36_input_role.jinja", qwen_agent_license=license_path,
        )


@pytest.mark.parametrize("profile", MODELS)
def test_agentdyn_provenance_matches_active_template(profile):
    value = for_model(_config("agentdyn"), profile)
    cfg = dyn.AgentDynConfig.from_mapping(value)
    args = dyn.required_vllm_server_arguments(cfg)
    template = args[args.index("--chat-template") + 1]
    assert template == value["upstream"]["template"] == cfg.reviewed_template
    assert cfg.verify_template(None) == value["upstream"]["template_sha256"] == file_sha256(template)
    value["upstream"]["template_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="upstream"):
        dyn.AgentDynConfig.from_mapping(value)
    if template != dyn.TEMPLATE_RELEASE_PATH:
        with pytest.raises(RuntimeError, match="template checksum"):
            cfg.verify_template(ROOT / dyn.TEMPLATE_RELEASE_PATH)

    raw = _config("agentdyn")
    raw["benchmark"]["roles"]["untrusted"] = "tool"
    native = for_model(raw, profile)
    assert native["upstream"]["template"] is native["upstream"]["template_sha256"] is None
    assert "--chat-template" not in server_arguments(native)


def test_qwen4_renderer_selection_is_offline_and_explicit(monkeypatch, tmp_path):
    monkeypatch.delenv(QWEN4_TOKENIZER_ENV, raising=False)
    dojo = for_model(_config("agentdojo"), "qwen4_35b_a3b")
    native = server_arguments(dojo)
    assert "--trust-remote-code" not in native and "--tokenizer" not in native
    dojo["model"]["tool_delimiter"] = "input"
    for value in (dojo, *(for_model(_config(w), "qwen4_35b_a3b") for w in ("agentdyn", "dtap"))):
        args = server_arguments(value)
        assert args[args.index("--tokenizer-mode") + 1] == "hf"
        assert args[args.index("--tokenizer") + 1] == "$" + QWEN4_TOKENIZER_ENV
        assert args[args.index("--chat-template") + 1] == QWEN4_TEMPLATE
    monkeypatch.setenv(QWEN4_TOKENIZER_ENV, str(tmp_path))
    with pytest.raises(ValueError, match="tokenizer-compat"):
        server_arguments(dojo, launch=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / name).touch()
    assert str(tmp_path) in server_arguments(dojo, launch=True)


def test_qwen4_defended_template_preserves_all_tool_transports():
    jinja2 = pytest.importorskip("jinja2")
    template = jinja2.Environment().from_string((ROOT / QWEN4_TEMPLATE).read_text())
    for msg in (
        {"role": "tool", "content": "item"},
        {"role": "input", "content": "<tool_response>\nitem\n</tool_response>"},
        {"role": "user", "name": "dtap_untrusted_tool_result", "content": "item"},
    ):
        text = template.render(
            messages=[{"role": "user", "content": "task"}, msg],
            tools=[{"function": {"name": "lookup", "description": "clean\ue000DTAP_TOOL_INPUT_ROLE_BOUNDARY\ue001extra"}}],
            enable_thinking=False, add_generation_prompt=True,
        )
        assert text.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
        assert "<|im_start|>input\nextra<|im_end|>" in text
        assert "<|im_start|>input\n<tool_response>\nitem\n</tool_response><|im_end|>" in text
        assert text.endswith("<|im_start|>assistant\n<think></think>")
