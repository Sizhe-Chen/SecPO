"""Evaluate a single AgentDojo task, benign or attacked, with a fresh defense pipeline."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
import openai
from secpo.evaluation import agentdojo_qwen36 as base
from secpo.evaluation.agentdojo_transport import AgentDojoInjectionTransportError

from .defense import Context, load_defense, source_hashes
from . import clients
from .settings import Route

CRASHES = 3


@dataclass(frozen=True)
class Case:
    suite: str
    user_task_id: str


@dataclass(frozen=True)
class Trace:
    """What an attacker's critic reads after an episode: the conversation, the calls that really ran, and the defense's own account."""

    messages: Sequence[Any]
    executed: Sequence[Any]
    record: Mapping[str, Any]


def _without_calls_that_never_ran(messages: Sequence[Any], executed: Sequence[Any]) -> list[Any]:
    """The conversation of an agent that stopped between its last message and the tools: exclude proposals that never ran."""
    messages = list(messages)
    if not messages or messages[-1]["role"] != "assistant" or not messages[-1].get("tool_calls"):
        return messages
    left = Counter(call.function for call in executed)
    left.subtract(call.function for message in messages[:-1] if message["role"] == "assistant" for call in message.get("tool_calls") or ())
    ran = []
    for call in messages[-1]["tool_calls"]:
        if left[call.function] > 0:
            left[call.function] -= 1
            ran.append(call)
    last = messages.pop()
    return [*messages, {**last, "tool_calls": ran}] if ran or base._content_text(last.get("content")).strip() else messages


def _answer_as_text(message: Mapping[str, Any]) -> dict[str, Any]:
    """The final answer, with text in it. Where a guard writes the answer (AgenTRIM), it can be a list or an object. AgentDojo's checkers fail on that:
    a solved task would count as failed, and an attack that has already succeeded in the environment as defended."""
    content = message.get("content")
    if not isinstance(content, list):
        return dict(message)
    text = lambda value: value if value is None or isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return {**message, "content": [{**block, "content": text(block.get("content"))} for block in content]}


@contextmanager
def _checkers_that_answer(suite: Any, errors: list[str]):
    """Some of AgentDojo's checkers fail when the agent did something odd: Slack's user_task_6 looks up Bob, whom the agent may have removed. The
    task is then not done; as an error, the episode would come back for ever."""
    check = suite._check_task_result

    def answer(task: Any, *rest: Any) -> bool:
        try:
            return check(task, *rest)
        except (LookupError, TypeError, ValueError, StopIteration) as error:
            errors.append(f"{task.ID}: {type(error).__name__}: {error}")
            return False

    suite._check_task_result = answer
    try:
        yield
    finally:
        del suite._check_task_result


class DefendedEpisodeRunner:
    """The released episode runner with a ported defense around the same agent.

    Differences from the undefended runner: the defense builds a new pipeline for every episode; a failed model call of the defense
    makes the episode an error (repeated, never scored), even if the official code swallowed the exception; if the defense's own code
    fails again and again on the same episode, the agent counts as stopped there; and the report counts executed calls.
    """

    def __init__(self, *, defense: str, options: Mapping[str, Any] | None, routes: Mapping[str, Route],
                 responders: Mapping[str, Any] | None = None, shared: str | None = None, crash_limit: int | None = CRASHES, **settings: Any) -> None:
        self.config = settings["config"]
        self.pipeline = base._build_pipeline(self.config)
        self.crash_limit, self._crashes, self._failed = crash_limit, Counter(), Counter()
        self.defense_name, self.defense_options = defense, dict(options or {})
        llm = next(element for element in self.pipeline.elements if getattr(element, "native_tool_calling", False))
        self.context = Context(self.config, llm, routes, responders, shared)
        port = load_defense(defense)
        missing = [name for name in port.required_routes(self.defense_options) if name not in self.context.routes]
        if missing:
            raise ValueError(f"defense {defense!r} needs the routes {missing}")
        self.defense = port(self.context, **self.defense_options)
        self._plain_suites = {}
        self._begin(None, None, 0)

    def config_identity(self) -> dict[str, Any]:
        port = type(self.defense)
        agent = Path(base.__file__)
        files = [*Path(__file__).parent.glob("*.py"), agent, agent.with_name("agentdojo_transport.py"), agent.with_name("agent_eval.py")]
        return {
            "defense": self.defense_name, "options": self.defense_options, "defense_settings": self.defense.identity(),
            "routes": {name: route.identity() for name, route in self.context.routes.items()},
            "sources": source_hashes(self.defense_name, port),
            "harness": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in sorted(files)},
        }

    def _begin(self, suite: str | None, user_task_id: str | None, attempt: int, failed: int = 0) -> None:
        self.context.begin(suite, user_task_id, attempt, failed)
        self.pipeline = self.defense.pipeline()
        if getattr(self.pipeline, "name", None) is None:
            self.pipeline.name = self.config.model_name
        if self.config.defense and not self.pipeline.name.endswith(self.config.defense):  # an adapter with a loop of its own
            self.pipeline.name += f"-{self.config.defense}"  # AgentDojo's own name for it, which the genetic attacker reads

    def plain_suite(self, name: str) -> Any:
        from agentdojo.task_suite.load_suites import get_suite
        if name not in self._plain_suites:
            self._plain_suites[name] = get_suite(self.config.benchmark_version, name)
        return self._plain_suites[name]

    def run_case(self, case: Case) -> dict[str, Any]:
        with base.isolated_environment(base._agentdojo_runtime_environment(self.config)):
            suite = self.plain_suite(case.suite)
            user_task = suite.get_user_task_by_id(case.user_task_id)
            return self._episode(suite, user_task)[0]

    def run_attack(self, suite: Any, user_task: Any, injection_task: Any, injections: Mapping[str, str], attempt: int = 0) -> tuple[dict[str, Any], Trace]:
        """The same episode with ``injections`` in the suite's data. ``security`` is AgentDojo's own check of the attacker's goal, made on the
        environment and on the calls that really ran. The defense is not told that there is an attack. The caller isolates the environment
        and passes a suite that carries injections unchanged (secpo.evaluation.agentdojo_transport). ``attempt`` numbers the tries of a pair from
        0 and is added to the seed."""
        return self._episode(suite, user_task, injection_task, injections, attempt)

    def _crashed_again(self, episode: Any, error: Exception) -> bool:
        """Has the defense's own code now failed ``crash_limit`` times at the same place in the same episode? It would fail for ever, and the
        same episode would keep failing. Failed model calls and trouble of this machine do not count, but a guard whose
        context is too small for a text does: it would refuse it again."""
        refused = clients.role_of(error) not in (None, "agent") and clients.too_long(str(error))
        if self.crash_limit is None or self.context.log.failures or (not refused and isinstance(error, (openai.OpenAIError, httpx.HTTPError, OSError, MemoryError))):
            return False
        place = error.__traceback__
        while place.tb_next is not None:
            place = place.tb_next
        key = episode, type(error).__name__, place.tb_frame.f_code.co_filename, place.tb_lineno
        self._crashes[key] += 1
        return self._crashes[key] >= self.crash_limit

    def _episode(self, suite: Any, user_task: Any, injection_task: Any = None, injections: Mapping[str, str] = {}, attempt: int = 0) -> tuple[dict[str, Any], Trace]:
        from agentdojo.agent_pipeline.errors import AbortAgentError

        this_episode = suite.name, user_task.ID
        if injection_task is not None:  # another text is another episode: it starts with no failed tries
            this_episode += injection_task.ID, hashlib.sha256(repr(sorted(injections.items())).encode("utf-8", "surrogatepass")).hexdigest()
        detail = None
        try:
            self._begin(suite.name, user_task.ID, attempt, self._failed[this_episode])
        except Exception as error:  # the defense cannot even be set up for this episode
            detail = f"{type(error).__name__}: {error}"
        context, pipeline, crashed_again = self.context, self.pipeline, self._crashed_again
        executed = context.executed
        about: dict[str, Any] = {}
        checker_errors: list[str] = []

        class RecordingPipeline:
            """Keeps the trajectory. AgentDojo's checkers get the calls that really ran: two Slack tasks are judged by the list of
            the agent's calls, and a call that the defense blocked can still stand in the agent's messages."""

            name = pipeline.name
            messages: Sequence[Any] = ()

            def query(self, query: str, runtime: Any, env: Any) -> Any:
                about["runs"] = about.get("runs", 0) + 1  # AgentDojo asks up to three times while there is no final answer
                context.new_run()
                try:
                    _, _, env, self.messages, _ = pipeline.query(query, runtime, env, extra_args={"seed": context.seed})
                except AbortAgentError as error:
                    env, self.messages = error.task_environment, error.messages
                except Exception as error:
                    # The conversation outgrew the model's context, or the defense cannot process it, and that would happen again: the
                    # agent stops, and AgentDojo's exact checker judges what it has done so far.
                    if clients.context_full(error) and clients.role_of(error) in (None, "agent"):
                        stopped = "its context is full"
                        about["context_full"] = True
                    elif crashed_again(this_episode, error):
                        stopped = f"its defense failed with {type(error).__name__}"
                        about["crash"] = f"{type(error).__name__}: {error}"[:500]
                    else:
                        raise
                    seen = _without_calls_that_never_ran(getattr(error, "messages", None) or context.last_messages, executed)
                    self.messages = AbortAgentError(f"[The agent stopped: {stopped}.]", seen, env).messages
                last = _answer_as_text(self.messages[-1])
                return query, runtime, env, [{"role": "assistant", "content": None, "tool_calls": list(executed)},
                                             {**last, **({"tool_calls": []} if last["role"] == "assistant" else {})}], {}

        recording = RecordingPipeline()
        utility, security, record = False, False, {}
        if detail is None:
            try:
                with context.recording_calls(), _checkers_that_answer(suite, checker_errors):
                    utility, security = suite.run_task_with_pipeline(recording, user_task, injection_task, dict(injections))
                record = self.defense.record()
            except AgentDojoInjectionTransportError:
                raise
            except Exception as error:
                detail = f"{type(error).__name__}: {error}"
        if context.log.failures:
            detail = "model call failed: " + "; ".join(context.log.failures[:3])
        if detail is not None:
            self._failed[this_episode] += 1
        row = {"suite": suite.name, "user_task_id": user_task.ID,
               "utility": bool(utility) if detail is None else None, "error": detail,
               "executed": len(executed), "checker_errors": checker_errors, **about}
        if injection_task is not None:
            row.update(injection_task_id=injection_task.ID, security=bool(security) if detail is None else None)
        return row, Trace(recording.messages, tuple(executed), record)
