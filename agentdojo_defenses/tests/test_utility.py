"""Offline tests. Use the base dependencies and the pinned AgentDojo checkout."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from adh.__main__ import PROFILE, cases, check, collect
from adh.runner import Case, _without_calls_that_never_ran
from adh.settings import CONFIGS, SUITES, read_json, victim_config
from adh.testing import make_runner, text_reply


def test_input_catalog():
    inputs = read_json(CONFIGS / "inputs.json")
    names = {p.parent.name for p in (CONFIGS.parent / "defenses").glob("*/adapter.py")}
    assert names == inputs.keys()
    assert len(names - {"undefended"}) == 30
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


@pytest.mark.parametrize("name", ["undefended", "promptarmor"])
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
