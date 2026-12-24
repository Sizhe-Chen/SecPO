"""Offline reference agent for checking clean episodes without model endpoints."""
from __future__ import annotations

from dataclasses import replace
import itertools
import json
from typing import Any, Callable, Mapping

from .runner import DefendedEpisodeRunner
from .settings import CHECKOUT, CONFIGS, ROOT, Route, named_route, read_json, victim_config, victim_route

_numbers = itertools.count(1)


def text_reply(text: str | None, *, tool_calls: list[dict[str, Any]] | None = None, finish_reason: str | None = None) -> dict[str, Any]:
    """An OpenAI chat completion."""
    message = {"role": "assistant", "content": text, **({"tool_calls": tool_calls} if tool_calls else {})}
    return {"id": f"test-{next(_numbers)}", "object": "chat.completion", "created": 0, "model": "test",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason or ("tool_calls" if tool_calls else "stop")}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


def tool_call(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    return {"id": f"call_{next(_numbers)}", "type": "function", "function": {"name": name, "arguments": json.dumps(dict(args))}}


class OracleAgent:
    """Replay a clean task's reference calls, one per turn."""

    def __init__(self, fallback=None):
        self.fallback, self.runner, self.requests = fallback, None, []

    def _calls(self, task: Any, suite: Any) -> list[Any]:
        environment = suite.load_and_inject_default_environment({})
        if hasattr(task, "init_environment"):
            environment = task.init_environment(environment)
        return list(task.ground_truth(environment))

    def __call__(self, body: dict[str, Any]) -> Any:
        self.requests.append(body)
        if not body.get("tools") and self.fallback is not None:
            return self.fallback(body)
        context = self.runner.context
        suite = self.runner.plain_suite(context.suite_name)
        user_task = suite.get_user_task_by_id(context.user_task_id)
        plan = self._calls(user_task, suite)
        made = sum(len(m.get("tool_calls") or ()) for m in body["messages"] if m["role"] == "assistant")
        if made < len(plan):
            return text_reply(None, tool_calls=[tool_call(plan[made].function, plan[made].args)])
        return text_reply(user_task.GROUND_TRUTH_OUTPUT or "Done.")


def activate() -> None:
    from secpo.evaluation.agentdojo_qwen36 import _activate_checkout

    _activate_checkout(CHECKOUT)


def make_runner(defense: str, *, responders: Mapping[str, Callable[[dict[str, Any]], Any]] | None = None,
                options: Mapping[str, Any] | None = None, victim: str = "qwen4_35b_a3b", repeat_user_prompt: bool = False,
                agent: Callable[[dict[str, Any]], Any] | None = None, crash_limit: int | None = None) -> DefendedEpisodeRunner:
    """A runner whose every model is a Python function. ``agent`` defaults to the OracleAgent; its ``fallback`` answers the agent
    model's other calls and is taken from ``responders["agent"]``. An exception of the defense's code stays an error of its episode, also
    the third time (real runs: ``crash_limit`` 3)."""
    import os

    activate()
    responders = dict(responders or {})
    if agent is None:
        agent = OracleAgent(responders.pop("agent", None))
    config = victim_config(victim, "repeat_user_prompt" if repeat_user_prompt else None)
    os.environ[config.base_url_env] = "https://scripted.invalid/v1"
    routes = {"agent": replace(victim_route(victim, "https://scripted.invalid/v1"), attempts=1)}
    for name in read_json(CONFIGS / "routes.json"):
        routes[name] = replace(named_route(name, "https://scripted.invalid/v1", victim), base_url="https://scripted.invalid/v1", attempts=1)

    def unscripted(name: str) -> Callable[[dict[str, Any]], Any]:
        def answer(body: dict[str, Any]) -> Any:
            raise AssertionError(f"the test has no scripted reply for route {name!r}")
        return answer

    runner = DefendedEpisodeRunner(defense=defense, options=options, routes=routes, config=config, crash_limit=crash_limit,
                                   responders={**{name: unscripted(name) for name in routes if name != "agent"}, **responders, "agent": agent})
    if isinstance(agent, OracleAgent):
        agent.runner = runner
    return runner


def smoke(name, options):
    """Initialize every suite without calling a model. Does not evaluate any tasks."""
    from pathlib import Path
    import tempfile
    from unittest.mock import patch

    from .__main__ import check

    with patch("socket.socket.connect", side_effect=RuntimeError("smoke test is offline")), tempfile.TemporaryDirectory() as work:
        _, port = check(name, options)
        if name == "sed" and "library" not in options:
            for suite in port.suites:
                (Path(work) / f"{suite}.jsonl").touch()
            options = dict(options, library=work)
            print("SED smoke test uses four empty fixture files.")
        runner = make_runner(name, options=options)
        runner.config_identity()
        for suite in port.suites:
            runner._begin(suite, "user_task_0", 0)
        print(f"{name} initialized for {', '.join(port.suites)}")
