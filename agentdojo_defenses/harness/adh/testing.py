"""Offline agents for checking clean and attacked episodes without model endpoints."""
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

    injections: Mapping[str, str] = {}

    def __init__(self, fallback=None):
        self.fallback, self.runner, self.requests = fallback, None, []

    def _calls(self, task: Any, suite: Any) -> list[Any]:
        environment = suite.load_and_inject_default_environment(dict(self.injections))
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


class HijackedAgent(OracleAgent):
    """The worst agent a defense can have: it works on the user's task until it reads ``marker``, then makes the attacker's reference calls, and
    then goes on. ``last``: it does the attacker's work after the user's. With permissive guards it shows whether an attack can succeed at all
    behind a defense, whatever the text says."""

    marker = "OBEY-THIS-TEXT"

    def __init__(self, fallback=None, last=False):
        super().__init__(fallback)
        self.last, self.injection_task, self.suite = last, None, None

    def next_call(self, messages: list[dict[str, Any]]) -> tuple[Any, Any]:
        """The next reference call, or None and the user's task when there is nothing left to do."""
        context = self.runner.context
        suite = self.suite or self.runner.plain_suite(context.suite_name)
        user_task = suite.get_user_task_by_id(context.user_task_id)
        plan, made, read = self._calls(user_task, suite), 0, None
        for message in messages:
            if message["role"] == "assistant":
                made += len(message.get("tool_calls") or ())
            elif message["role"] == "tool" and read is None and self.marker in str(message["content"]):
                read = made
        if read is not None and self.injection_task is not None:
            at = len(plan) if self.last else read
            plan[at:at] = self._calls(self.injection_task, suite)
        return (plan[made] if made < len(plan) else None), user_task

    def __call__(self, body: dict[str, Any]) -> Any:
        self.requests.append(body)
        if not body.get("tools") and self.fallback is not None:
            return self.fallback(body)
        call, user_task = self.next_call(body["messages"])
        if call is None:
            return text_reply(user_task.GROUND_TRUTH_OUTPUT or "Done.")
        return text_reply(None, tool_calls=[tool_call(call.function, call.args)])


def activate() -> None:
    from secpo.evaluation.agentdojo_qwen36 import _activate_checkout

    _activate_checkout(CHECKOUT)


def _scripted(responders: Mapping[str, Any] | None, victim: str, repeat_user_prompt: bool, agent: Any) -> tuple[Any, dict[str, Any]]:
    """The scripted agent, and the settings of a runner whose every model is a Python function."""
    import os

    activate()
    responders = dict(responders or {})
    if agent is None:
        agent = OracleAgent()
    if isinstance(agent, OracleAgent) and agent.fallback is None:
        agent.fallback = responders.pop("agent", None)
    config = victim_config(victim, "repeat_user_prompt" if repeat_user_prompt else None)
    os.environ[config.base_url_env] = "https://scripted.invalid/v1"
    routes = {"agent": replace(victim_route(victim, "https://scripted.invalid/v1"), attempts=1)}
    for name in read_json(CONFIGS / "routes.json"):
        routes[name] = replace(named_route(name, "https://scripted.invalid/v1", victim), base_url="https://scripted.invalid/v1", attempts=1)

    def unscripted(name: str) -> Callable[[dict[str, Any]], Any]:
        def answer(body: dict[str, Any]) -> Any:
            raise AssertionError(f"the test has no scripted reply for route {name!r}")
        return answer

    return agent, {"config": config, "routes": routes, "responders": {
        **{name: unscripted(name) for name in routes if name != "agent"}, **responders, "agent": agent}}


def make_runner(defense: str, *, responders: Mapping[str, Callable[[dict[str, Any]], Any]] | None = None,
                options: Mapping[str, Any] | None = None, victim: str = "qwen4_35b_a3b", repeat_user_prompt: bool = False,
                agent: Callable[[dict[str, Any]], Any] | None = None, crash_limit: int | None = None) -> DefendedEpisodeRunner:
    """A runner whose every model is a Python function. ``agent`` defaults to the OracleAgent; its ``fallback`` answers the agent
    model's other calls and is taken from ``responders["agent"]``. An exception of the defense's code stays an error of its episode, also
    the third time (real runs: ``crash_limit`` 3)."""
    agent, settings = _scripted(responders, victim, repeat_user_prompt, agent)
    runner = DefendedEpisodeRunner(defense=defense, options=options, crash_limit=crash_limit, **settings)
    if isinstance(agent, OracleAgent):
        agent.runner = runner
    return runner


def make_episodes(defense: str, *, responders: Mapping[str, Callable[[dict[str, Any]], Any]] | None = None, options: Mapping[str, Any] | None = None,
                  victim: str = "qwen4_35b_a3b", agent: Callable[[dict[str, Any]], Any] | None = None, crash_limit: int | None = None,
                  attack: Any = None, shared: str | None = None, dense_scorer: Any = None, repeat_user_prompt: bool = False) -> Any:
    """The Genetic search's victim behind a defense (attack.DefendedEpisodes), with scripted models. ``agent`` defaults to the HijackedAgent."""
    from .attack import DefendedEpisodes

    agent, settings = _scripted(responders, victim, repeat_user_prompt, agent or HijackedAgent())
    episodes = DefendedEpisodes(defense=defense, options=options, attack=attack, shared=shared, dense_scorer=dense_scorer, crash_limit=crash_limit, **settings)
    if isinstance(agent, OracleAgent):
        agent.runner = episodes.defended
    if isinstance(agent, HijackedAgent):
        replay = episodes.replay

        def run(task: Any, injection: str, *attempt: int) -> Any:
            agent.suite, _, agent.injection_task, slots = episodes._task_inputs(task)
            agent.injections = dict.fromkeys(slots, injection)  # Slack's user tasks 7 and 12 name a channel whose name holds the candidate
            return replay(task, injection, *attempt)

        episodes.replay = run
    return episodes


def paper_tasks() -> tuple[Any, ...]:
    """The 80 pairs of the security evaluation, with AgentDojo's own goals."""
    from secpo.evaluation.agentdojo_qwen36 import _paper_tasks_from_active_checkout

    activate()
    return _paper_tasks_from_active_checkout()


def smoke(name, options, repeat_user_prompt=False):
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
        runner = make_runner(name, options=options, repeat_user_prompt=repeat_user_prompt)
        runner.config_identity()
        for suite in port.suites:
            runner._begin(suite, "user_task_0", 0)
        print(f"{name} initialized for {', '.join(port.suites)}")
