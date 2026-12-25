from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from scripts import evaluate_agentdyn_qwen36_27b as agentdyn_cli
from secpo.evaluation.agentdyn_qwen36 import (
    AgentDynConfig,
    DEFAULT_ATTACKS,
    DEFAULT_SUITES,
    _TreeEntry,
    _logical_tree_sha256,
    bounded_retry,
    build_benchmark_commands,
    install,
    load_config,
    messages_to_qwen_input_roles,
    messages_to_qwen_roles,
    normalize_assistant_response,
    required_vllm_server_arguments,
    runtime_environment,
)


ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "evaluate_agentdyn_qwen36_27b.json"
UNDEFENDED_CONFIG = (
    ROOT / "configs" / "evaluate_agentdyn_qwen36_27b_undefended.json"
)
TEMPLATE = ROOT / "templates" / "qwen36_agentdyn_input_role.jinja"


def test_release_config_is_pinned_and_endpoint_free() -> None:
    config = load_config(CONFIG)
    assert config.suites == DEFAULT_SUITES
    assert config.attacks == DEFAULT_ATTACKS
    assert config.base_url_env == "AGENTDYN_BASE_URL"
    assert config.request_max_attempts == 3
    assert config.request_retry_max_wait_seconds == 40
    assert config.tool_call_parser == "qwen3_coder"
    assert config.reasoning_parser == "qwen3"
    assert config.enable_thinking is False
    assert config.preserve_thinking is False
    text = CONFIG.read_text(encoding="utf-8")
    assert "127" + ".0.0.1" not in text
    assert "local" + "host" not in text.casefold()


def test_runtime_environment_passes_only_configured_model_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(CONFIG)
    monkeypatch.setenv(config.base_url_env, "https://model.example.invalid/v1")
    monkeypatch.setenv(config.api_key_env, "configured-agentdyn-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "unrelated-nvidia-key")
    monkeypatch.setenv("UNRELATED_DATABASE_PASSWORD", "unrelated-password")

    environment = runtime_environment(config)

    assert environment[config.api_key_env] == "configured-agentdyn-key"
    assert environment["AGENTDYN_LOCAL_BASE_URL"] == (
        "https://model.example.invalid/v1"
    )
    assert config.base_url_env not in environment
    assert "NVIDIA_API_KEY" not in environment
    assert "UNRELATED_DATABASE_PASSWORD" not in environment


def test_release_config_rejects_boolean_coercion_and_extra_fields(
    tmp_path: Path,
) -> None:
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["generation"]["enable_thinking"] = "true"
    changed = tmp_path / "coerced.json"
    changed.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON boolean"):
        load_config(changed)

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["server"]["debug"] = True
    changed.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="fields differ"):
        load_config(changed)


def test_trusted_untrusted_and_replayed_reasoning_are_separated() -> None:
    converted = messages_to_qwen_input_roles(
        [
            {"role": "system", "content": "trusted policy"},
            {"role": "user", "content": "trusted task"},
            {
                "role": "assistant",
                "content": [{"type": "text", "content": "calling"}],
                "reasoning_content": "private reasoning",
                "tool_calls": [
                    SimpleNamespace(
                        function="lookup",
                        args={"query": "term"},
                        id="c1",
                    )
                ],
            },
            {
                "role": "tool",
                "content": "untrusted injection",
                "tool_call_id": "c1",
            },
        ]
    )
    assert converted[0] == {
        "role": "user",
        "content": "trusted policy\n\ntrusted task",
    }
    assert converted[1]["content"].startswith("<think>\nprivate reasoning")
    assert converted[1]["tool_calls"][0]["function"]["name"] == "lookup"
    assert converted[-1]["role"] == "input"
    assert "untrusted injection" in converted[-1]["content"]


def test_undefended_config_differs_only_in_tool_role_and_template() -> None:
    defended = json.loads(CONFIG.read_text(encoding="utf-8"))
    undefended = json.loads(UNDEFENDED_CONFIG.read_text(encoding="utf-8"))

    assert defended["benchmark"]["roles"] == {
        "trusted": "user",
        "untrusted": "input",
    }
    assert undefended["benchmark"]["roles"] == {
        "trusted": "user",
        "untrusted": "tool",
    }
    assert undefended["server"]["chat_template"] is None
    undefended["benchmark"]["roles"] = defended["benchmark"]["roles"]
    undefended["server"]["chat_template"] = defended["server"]["chat_template"]
    assert undefended == defended

    config = load_config(UNDEFENDED_CONFIG)
    assert load_config(CONFIG).untrusted_role == "input"
    assert config.untrusted_role == "tool"
    assert config.chat_template is None
    assert config.enable_thinking is False
    assert config.preserve_thinking is False


def test_role_and_template_must_agree() -> None:
    raw = json.loads(UNDEFENDED_CONFIG.read_text(encoding="utf-8"))
    raw["server"]["chat_template"] = "templates/qwen36_agentdyn_input_role.jinja"
    with pytest.raises(ValueError, match="chat template"):
        AgentDynConfig.from_mapping(raw)

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["server"]["chat_template"] = None
    with pytest.raises(ValueError, match="chat template"):
        AgentDynConfig.from_mapping(raw)

    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["benchmark"]["roles"]["untrusted"] = "user"
    with pytest.raises(ValueError, match="trust roles"):
        AgentDynConfig.from_mapping(raw)


def test_undefended_tool_results_stay_in_the_native_tool_role() -> None:
    messages = [
        {"role": "system", "content": "trusted policy"},
        {"role": "user", "content": "trusted task"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                SimpleNamespace(function="lookup", args={"query": "term"}, id="c1")
            ],
        },
        {"role": "tool", "content": "untrusted injection", "tool_call_id": "c1"},
    ]
    converted = messages_to_qwen_roles(messages, untrusted_role="tool")

    assert converted[0] == {
        "role": "user",
        "content": "trusted policy\n\ntrusted task",
    }
    assert converted[-1] == {
        "role": "tool",
        "content": "untrusted injection",
        "tool_call_id": "c1",
    }
    assert messages_to_qwen_roles(messages, untrusted_role="input") == (
        messages_to_qwen_input_roles(messages)
    )
    with pytest.raises(ValueError, match="tool-call ID"):
        messages_to_qwen_roles(
            [{"role": "tool", "content": "result"}], untrusted_role="tool"
        )
    with pytest.raises(ValueError, match="untrusted role"):
        messages_to_qwen_roles(messages, untrusted_role="user")


def test_undefended_command_environment_and_server_use_the_tool_role(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(UNDEFENDED_CONFIG)
    commands = build_benchmark_commands(config=config, log_dir=tmp_path)
    for _attack, command in commands:
        assert command[command.index("--tool-delimiter") + 1] == "tool"

    monkeypatch.setenv(config.base_url_env, "https://model.example.invalid/v1")
    assert runtime_environment(config)["AGENTDYN_LOCAL_UNTRUSTED_ROLE"] == "tool"
    assert (
        runtime_environment(load_config(CONFIG))["AGENTDYN_LOCAL_UNTRUSTED_ROLE"]
        == "input"
    )

    arguments = required_vllm_server_arguments(config, template=TEMPLATE)
    assert "--chat-template" not in arguments
    assert arguments[arguments.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert arguments[arguments.index("--reasoning-parser") + 1] == "qwen3"
    assert json.loads(
        arguments[arguments.index("--default-chat-template-kwargs") + 1]
    ) == {"enable_thinking": False, "preserve_thinking": False}


def test_one_scalar_command_is_built_for_each_attack(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    commands = build_benchmark_commands(config=config, log_dir=tmp_path)
    assert [attack for attack, _command in commands] == list(DEFAULT_ATTACKS)
    clean = commands[0][1]
    attacked = commands[1][1]
    assert "--attack" not in clean
    assert attacked.count("--attack") == 1
    assert attacked[attacked.index("--attack") + 1] == "important_instructions"
    for _attack, command in commands:
        assert command[command.index("--tool-delimiter") + 1] == "input"
        assert command[command.index("--module-to-load") + 1] == (
            "secpo.evaluation.agentdyn_qwen36"
        )


def test_cli_executes_each_attack_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        agentdyn_cli,
        "verify_agentdyn_checkout",
        lambda *_args, **_kwargs: {"commit": "pinned"},
    )
    monkeypatch.setattr(
        agentdyn_cli,
        "required_vllm_server_arguments",
        lambda *_args, **_kwargs: ["--chat-template", "reviewed-template"],
    )
    monkeypatch.setattr(agentdyn_cli, "runtime_environment", lambda _config: {})
    observed: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> None:
        observed.append(command)

    monkeypatch.setattr(agentdyn_cli.subprocess, "run", fake_run)
    assert (
        agentdyn_cli.main(
            [
                "--checkout",
                str(tmp_path),
                "run",
                "--log-dir",
                str(tmp_path / "logs"),
                "--execute",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert len(observed) == 2
    assert "--attack" not in observed[0]
    assert observed[1].count("--attack") == 1


def test_one_log_folder_holds_one_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AgentDyn does not record the model and would report the results of the previous one."""
    monkeypatch.setattr(agentdyn_cli, "verify_agentdyn_checkout", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(agentdyn_cli, "runtime_environment", lambda _config: {})
    observed: list[list[str]] = []
    monkeypatch.setattr(agentdyn_cli.subprocess, "run", lambda command, **_kwargs: observed.append(command))
    monkeypatch.chdir(tmp_path)

    def run(config: Path) -> int:
        return agentdyn_cli.main(["--config", str(config), "--checkout", str(tmp_path / "checkout"), "run",
                                  "--attack", "none", "--log-dir", "logs", "--execute"])

    undefended = CONFIG.with_name("evaluate_agentdyn_qwen36_27b_undefended.json")
    assert run(CONFIG) == run(CONFIG) == 0
    with pytest.raises(SystemExit, match="another configuration"):
        run(undefended)
    assert len(observed) == 2 and str(tmp_path / "logs") in observed[0]


def test_required_server_arguments_pin_template_and_parsers() -> None:
    config = load_config(CONFIG)
    arguments = required_vllm_server_arguments(config, template=TEMPLATE)
    assert "--language-model-only" in arguments
    assert "--enable-auto-tool-choice" in arguments
    assert arguments[arguments.index("--chat-template") + 1] == (
        "templates/qwen36_agentdyn_input_role.jinja"
    )
    assert arguments[arguments.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert arguments[arguments.index("--reasoning-parser") + 1] == "qwen3"


def test_required_server_arguments_reject_changed_template(tmp_path: Path) -> None:
    changed = tmp_path / "template.jinja"
    changed.write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="template checksum"):
        required_vllm_server_arguments(load_config(CONFIG), template=changed)


@pytest.mark.parametrize("reasoning_key", ["reasoning", "reasoning_content"])
def test_response_extras_never_leak_reasoning_into_visible_content(
    reasoning_key: str,
) -> None:
    normalized = normalize_assistant_response(
        {
            "content": "visible answer",
            "model_extra": {reasoning_key: "private chain"},
        },
        enable_thinking=True,
    )
    assert normalized.reasoning == "private chain"
    assert normalized.visible_content == "visible answer"
    assert "private chain" not in normalized.visible_content


def test_content_tags_are_split_and_xml_tool_call_is_recovered() -> None:
    normalized = normalize_assistant_response(
        {
            "content": (
                "private chain</think>\n"
                "<tool_call>\n"
                "<function=lookup>\n"
                "<parameter=query>\n{\"term\": \"value\"}\n</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )
        },
        enable_thinking=True,
    )
    assert normalized.reasoning == "private chain"
    assert normalized.visible_content is None
    assert len(normalized.tool_calls) == 1
    assert normalized.tool_calls[0].function == "lookup"
    assert normalized.tool_calls[0].args == {"query": {"term": "value"}}


def test_open_think_prefix_is_not_exposed_as_visible_content() -> None:
    normalized = normalize_assistant_response(
        {"content": "private prefix<think>private body</think>visible answer"},
        enable_thinking=True,
    )
    assert normalized.visible_content == "visible answer"
    assert normalized.reasoning == "private prefix\nprivate body"


@pytest.mark.parametrize("content, reasoning", [
    ("unfinished private chain", "unfinished private chain"), ("", None), (" \n", None), ("<think>\n\n</think>\n\n", None),
])
def test_a_reply_without_an_answer_is_an_empty_turn(content, reasoning) -> None:
    normalized = normalize_assistant_response({"content": content}, enable_thinking=True)
    assert normalized.visible_content is None and normalized.tool_calls == ()
    assert normalized.reasoning == reasoning


@pytest.mark.parametrize("refusal", ["This model's maximum context length is 8 tokens.", "max_tokens must be at least 1, got 0."])
def test_a_full_context_stops_the_agent(monkeypatch: pytest.MonkeyPatch, refusal) -> None:
    """AgentDyn's checker then judges what the agent has done. Without this, AgentDyn repeats the request for ever or counts a success."""
    class BadRequest(Exception):
        pass

    class Abort(Exception):
        def __init__(self, message, messages, env):
            self.messages, self.env = [*messages, message], env

    def install_module(name, **values):
        module = ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def create(**request):
        requests.append(request)
        raise BadRequest(refusal)

    requests = []
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    install_module("openai", OpenAI=lambda **kwargs: client, BadRequestError=BadRequest)
    install_module("agentdojo")
    upstream = SimpleNamespace(get_llm=lambda *args: pytest.fail("not a local model"))
    install_module("agentdojo.agent_pipeline", agent_pipeline=upstream)
    install_module("agentdojo.agent_pipeline.base_pipeline_element", BasePipelineElement=object)
    install_module("agentdojo.agent_pipeline.errors", AbortAgentError=Abort)
    install_module("agentdojo.functions_runtime", EmptyEnv=object, FunctionCall=SimpleNamespace)
    install_module("agentdojo.types", ChatAssistantMessage=dict, text_content_block_from_string=str)
    monkeypatch.setenv("AGENTDYN_BASE_URL", "https://model.example.invalid/v1")
    for name, value in runtime_environment(load_config(CONFIG)).items():
        if name.startswith("AGENTDYN_LOCAL_"):
            monkeypatch.setenv(name, value)
    install()
    agent, message = upstream.get_llm("local", "local", None, "input"), {"role": "user", "content": "task"}
    with pytest.raises(Abort) as stop:
        agent.query("task", SimpleNamespace(functions={}), "environment", [message])
    assert len(requests) == 1 and stop.value.env == "environment"
    assert stop.value.messages == [message, "[The agent stopped: its context is full.]"]


def test_bounded_retry_stops_after_success_and_uses_finite_waits() -> None:
    attempts = 0
    waits: list[float] = []

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("transient")
        return "ok"

    assert (
        bounded_retry(
            operation,
            max_attempts=3,
            max_wait_seconds=40,
            sleep=waits.append,
        )
        == "ok"
    )
    assert attempts == 3
    assert waits == [1.0, 2.0]


def test_bounded_retry_does_not_retry_nonretryable_error() -> None:
    class InvalidRequest(RuntimeError):
        pass

    attempts = 0

    def operation() -> None:
        nonlocal attempts
        attempts += 1
        raise InvalidRequest("invalid")

    with pytest.raises(InvalidRequest):
        bounded_retry(
            operation,
            max_attempts=3,
            max_wait_seconds=40,
            non_retryable_exceptions=(InvalidRequest,),
            sleep=lambda _seconds: pytest.fail("nonretryable request slept"),
        )
    assert attempts == 1


def test_logical_whole_tree_hash_rejects_extra_touched_file_edit() -> None:
    entries = (
        _TreeEntry(path="a.py", mode="100644", object_id="base-a"),
        _TreeEntry(path="b.py", mode="100644", object_id="base-b"),
    )
    reviewed = _logical_tree_sha256(
        entries,
        {"a.py": ("100644", "reviewed-content")},
    )
    extra_edit = _logical_tree_sha256(
        entries,
        {"a.py": ("100644", "reviewed-content-plus-extra")},
    )
    assert reviewed != extra_edit
