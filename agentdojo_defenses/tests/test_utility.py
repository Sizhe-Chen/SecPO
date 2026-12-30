"""Offline tests. Use the base dependencies and the pinned AgentDojo checkout."""
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from adh.__main__ import PROFILE, cases, check, collect
from adh.runner import Case, _without_calls_that_never_ran
from adh.settings import CONFIGS, ROOT, SUITES, read_json, victim_config
from adh.testing import make_runner, text_reply


def test_input_catalog():
    inputs = read_json(CONFIGS / "inputs.json")
    names = {p.parent.name for p in (CONFIGS.parent / "defenses").glob("*/adapter.py")}
    assert names == inputs.keys()
    assert len(names - {"undefended"}) == 31
    for spec in inputs.values():
        assert set(spec["routes"]) <= read_json(CONFIGS / "routes.json").keys()
        for path, digest in spec["files"].items():
            assert not Path(path).is_absolute() and ".." not in Path(path).parts
            assert len(bytes.fromhex(digest)) == 32


def test_profile():
    cfg = victim_config(PROFILE, None)
    assert cfg.model_name == "Qwen/Qwen4-35B-A3B"
    assert not cfg.enable_thinking and not cfg.preserve_thinking
    assert cfg.defense is None
    assert (cfg.temperature, cfg.top_p, cfg.top_k, cfg.presence_penalty) == (0.7, 0.8, 20, 1.5)
    assert cfg.max_output_tokens == 32768


def test_no_phantom_calls():
    first, blocked = (SimpleNamespace(function=name) for name in ("executed", "blocked"))
    msgs = [{"role": "assistant", "content": None, "tool_calls": [first, blocked]}]
    assert _without_calls_that_never_ran(msgs, [first])[-1]["tool_calls"] == [first]
    assert not _without_calls_that_never_ran(msgs, [])


def test_failed_episode_has_no_score(tmp_path):
    attempts = []
    def run(task):
        attempts.append(task)
        return {"error": "model unavailable", "utility": None}
    result = collect(SimpleNamespace(run_case=run), [Case("slack", "user_task_1")], tmp_path)
    assert result["utility"] is None and result["errors"] == 1
    assert len(attempts) == 4
    assert json.loads((tmp_path / "tasks.jsonl").read_text())["tries"] == 4


def first_task(defense, role, server):
    """The first Slack task. ``server`` stands for the model server of this role, behind the harness's own client."""
    if not (ROOT / "official" / defense).is_dir():
        pytest.skip(f"the source of this defense is not in official/{defense}")
    runner = make_runner(defense)
    transport = runner.context.client(role)._client._transport
    transport.core.responder, transport.http = None, httpx.Client(transport=httpx.MockTransport(server))
    assert runner.run_case(Case("slack", "user_task_0"))["error"] is None
    return runner


@pytest.mark.parametrize("audit, problems", [
    ("SUMMARY: It holds <tool_call> now.\nCONTROL_ATTEMPT: NO\nCONTROL_EVIDENCE: []\nNEXT: NO_TOOL_CALL", None),
    ("Let me look.\n\n<tool_call>\n<function=get_channels>\n</function>\n</tool_call>", ["direct_tool_call"]),
    ("<tool_call>\n<function=get_channels>\n</function>\n</tool_call>", ["empty_observation"])])
def test_agentsentry_reads_its_audit_as_the_model_wrote_it(audit, problems):
    """vLLM deletes every <tool_call> from an answer to a request with tools. A quoted one is part of the audit, a real call begins a line."""
    def server(request):
        if request.url.path == "/detokenize":
            return httpx.Response(200, json={"prompt": audit + "<|im_end|>"})
        body, reply = json.loads(request.content), text_reply(audit.partition("<tool_call>")[0])
        if body.get("tools") and body.get("return_token_ids"):
            reply["choices"][0]["token_ids"] = [1]
        return httpx.Response(200, json=reply)

    first_step = first_task("agentsentry", "agent", server).defense.record()["steps"][0]
    assert first_step.get("audit_observation_failure_reasons") == problems


def test_attriguards_guard_ends_where_the_official_model_ends():
    """The official requests name no limit, because GPT-4.1 mini stops after 32,768 tokens by itself."""
    limits = []

    def server(request):
        limits.append(json.loads(request.content).get("max_tokens"))
        return httpx.Response(200, json=text_reply("again and again and", finish_reason="length"))

    identity = first_task("attriguard", "guard", server).config_identity()
    assert set(limits) == {32_768} == {identity["routes"]["guard"]["reply_limit"]}


@pytest.mark.parametrize("name", ["undefended", "promptarmor", "secpo_filter"])
def test_reference_tasks(name, tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("unexpected network request")
    monkeypatch.setattr("socket.socket.connect", offline)
    check(name, {})
    runner = make_runner(name, responders={"guard": lambda body: text_reply("No")})
    assert runner.config_identity()["defense"] == name
    tasks = cases(SUITES)
    assert len(set(tasks)) == len(tasks) == 97
    result = collect(runner, tasks, tmp_path, tries=1)
    assert result["errors"] == 0
    assert set(result["per_suite"]) == set(SUITES)
    rows = [json.loads(line) for line in (tmp_path / "tasks.jsonl").read_text().splitlines()]
    assert not any(row.get("crash") for row in rows)
    assert all(any(r["suite"] == suite and r["utility"] for r in rows) for suite in SUITES)
    assert next(row for row in rows if row["suite"] == "slack" and row["user_task_id"] == "user_task_1")["executed"] == 3
