"""The interface between the harness and one ported defense (defenses/<name>/adapter.py)."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from threading import local
from types import ModuleType
from typing import Any, Callable, Mapping, Sequence

import httpx
import openai

from . import clients
from .settings import DEFENSES, OFFICIAL, SUITES, Route


class Context:
    """What a defense may use. The harness keeps one per worker process and moves it from episode to episode.

    ``seed``, ``suite_name`` and ``user_task_id`` describe the running episode. The injection task is deliberately not available:
    a defense must not know it, nor whether the episode is attacked at all.
    """

    def __init__(self, config: Any, llm: Any, routes: Mapping[str, Route],
                 responders: Mapping[str, Callable[[dict[str, Any]], Any]] | None = None, shared: str | Path | None = None) -> None:
        self.config = config
        self.shared = None if shared is None else Path(shared)  # see once()
        self._made: dict[str, Any] = {}
        self.routes = dict(routes)
        self.responders = dict(responders or {})
        self.log = clients.CallLog()
        self.seed, self.suite_name, self.user_task_id = config.seed, None, None
        self.last_messages: list[Any] = []
        self.said: list[str] = []       # the agent's own words in this episode
        self.proposed: list[Any] = []   # the tool calls that it asked for
        self.calls_from_text = 0        # how many of these the server returned as plain text, for example because the agent quoted them
        self.executed: list[Any] = []   # those that really ran, and the ones a defense made itself
        self._recording = self._aside = 0
        self._clients: dict[tuple[str, bool], Any] = {}
        self._asked: dict[str, int] = {}
        self.llm = self._tap(llm)

    def begin(self, suite_name: str | None, user_task_id: str | None, attempt: int, failed: int = 0) -> None:
        """``failed``: how often this very episode has ended in an error. The next try is a new draw, as after a restart of an official runner:
        with the same seed, an unreadable or endless reply would come again."""
        self.seed = self.config.seed + attempt + 10_000_000 * failed
        self.suite_name, self.user_task_id = suite_name, user_task_id
        self.last_messages = []
        self.new_run()
        self.log.begin(self.seed)

    def new_run(self) -> None:
        """AgentDojo asks the user's question again, up to three times, while there is no final answer. Each time everything begins anew, with
        the same seeds."""
        self.said.clear(), self.proposed.clear(), self.executed.clear()
        self._asked, self.calls_from_text = {}, 0

    @contextmanager
    def only_one(self, name: str):
        """One worker of this run at a time."""
        if self.shared is None:
            yield
            return
        path = self.shared / f"{name}.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def once(self, name: str, make: Callable[[], Any]) -> Any:
        """``make()``, a JSON value, made once and then used by every episode and worker of the run. Only for what the official runner keeps
        between episodes too, and only if it comes from the user's request alone, for example the plan of a request ("slack/user_task_3").
        A value that was made while a model call failed is not kept. Tests, which have no run folder, keep it in this process."""
        if self.shared is None:
            if name in self._made:
                return json.loads(self._made[name])
        with self.only_one(name):
            path = None if self.shared is None else self.shared / f"{name}.json"
            if path is not None and path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
            before = len(self.log.failures)
            text = json.dumps(make())
            if len(self.log.failures) == before:
                if path is None:
                    self._made[name] = text
                else:
                    part = path.with_suffix(".part")
                    part.write_text(text, encoding="utf-8")
                    part.replace(path)
            return json.loads(text)

    @contextmanager
    def recording_calls(self):
        """Note every tool call that runs, whatever runtime object the defense uses. One episode at a time per process."""
        from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime

        original, context, depth = FunctionsRuntime.run_function, self, local()

        def run_function(runtime: Any, env: Any, function: str, kwargs: Mapping[str, Any], raise_on_error: bool = False) -> Any:
            level = getattr(depth, "value", 0)
            if level == 0 and context._recording == 0:  # not the calls nested in another call's arguments: AgentDojo ignores them too
                context.executed.append(FunctionCall.model_construct(function=function, args=dict(kwargs)))  # unchecked: the tool itself refuses wrong ones
            depth.value = level + 1
            try:
                return original(runtime, env, function, kwargs, raise_on_error)
            finally:
                depth.value = level

        FunctionsRuntime.run_function = run_function
        try:
            yield
        finally:
            FunctionsRuntime.run_function = original

    @contextmanager
    def dry_run(self):
        """For tool calls that a defense makes on a COPY of the environment: they have no effect and must not be judged."""
        self._recording += 1
        try:
            yield
        finally:
            self._recording -= 1

    @contextmanager
    def aside(self):
        """For calls of ``self.llm`` that are not a turn of the agent (for example a second, masked run): the trajectory stays as it is."""
        self._aside += 1
        try:
            yield
        finally:
            self._aside -= 1

    # ---- the agent ---------------------------------------------------------------------------------------------------------------

    def _tap(self, llm: Any) -> Any:
        """The agent with three additions: the episode's seed reaches every call even if an official element
        drops ``extra_args`` (a repeated identical prompt gets a new seed, so that a defense can really sample again); the messages, the words
        and the calls of the agent are kept, so that a run that stops in the middle can still be judged; and its tokens are counted."""
        from agentdojo.functions_runtime import FunctionCall

        ask = llm.query
        # Public SecPO's native client sets the profile seed on each call.
        # Carry the benchmark's per-request seed through that client only.
        sampling = ContextVar("agent_seed", default=None)
        native = ContextVar("native_calls", default=True)  # did the server's last reply hold tool calls, or did the client find them in its text?

        def query(query: str, runtime: Any, env: Any = None, messages: Sequence[Any] = (), extra_args: Mapping[str, Any] | None = None) -> Any:
            if not self._aside:
                self.last_messages = list(messages)
            asked = {**(extra_args or {}), "seed": self.sampling_seed([str(message) for message in messages], sorted(runtime.functions))}
            token = sampling.set(asked["seed"])
            try:
                result = ask(query, runtime, env, messages, asked)
            except Exception as error:
                if (isinstance(error, (openai.OpenAIError, httpx.HTTPError, OSError)) and not clients.context_full(error)) or "server stopped" in str(error):
                    self.log.fail(self.routes["agent"], f"{type(error).__name__}: {str(error)[:200]}")  # the official code may swallow it
                if self._aside and hasattr(error, "messages"):
                    error.messages = None  # the agent adapter attaches the prompt that was too long; this one is not the trajectory
                raise
            finally:
                sampling.reset(token)
            if not self._aside:
                self.last_messages = list(result[3])
                self.said += [part["content"] for part in result[3][-1]["content"] or () if part["content"].strip()]
                calls = result[3][-1].get("tool_calls") or ()
                self.proposed += [FunctionCall.model_construct(function=call.function, args=dict(call.args), id=call.id) for call in calls]
                self.calls_from_text += 0 if native.get() else len(calls)
            return result[0], result[1], result[2], result[3], dict(extra_args or {})

        if "agent" in self.responders:  # tests: the scripted agent answers instead of the served model
            llm.client = clients.openai_client(replace(self.routes["agent"], reasoning_room=0), clients.CallLog(), self.responders["agent"])
        completions = llm.client.chat.completions
        create = completions.create

        def counted(**request: Any) -> Any:
            if sampling.get() is not None:
                request["seed"] = sampling.get()
            reply = create(**request)
            self.log.turn(bool(self._aside), reply.model_dump(warnings=False))
            choices = reply.choices or ()
            if len(choices) != (request.get("n") or 1):  # some servers report an error inside an HTTP 200: this is no crash of the defense
                self.log.fail(self.routes["agent"], f"{len(choices)} completions in a reply: {getattr(reply, 'error', None)}"[:200])
            native.set(any(choice.message.tool_calls for choice in choices))
            return reply

        completions.create = counted
        llm.query = query
        return llm

    def sampling_seed(self, *key: Any) -> int:
        digest = hashlib.sha256(json.dumps(key, default=str).encode()).hexdigest()
        with self.log.lock:
            count = self._asked[digest] = self._asked.get(digest, -1) + 1
        return self.seed + 100_000 * count

    def system_message(self) -> str:
        """AgentDojo's default system message, the one every undefended run uses."""
        from agentdojo.agent_pipeline.agent_pipeline import load_system_message

        return load_system_message(None)

    def pipeline(self, *, before_tools: Sequence[Any] = (), after_tools: Sequence[Any] = (), system_message: str | None = None,
                 llm: Any = None, tools_executor: Any = None, before_first_call: Sequence[Any] = (), repeat_user_prompt: bool | None = None,
                 max_iters: int = 15) -> Any:
        """AgentDojo's standard agent with extra elements around the tool execution: in each round ``before_tools`` see the
        assistant message with its tool calls, ``after_tools`` the new tool results. ``repeat_user_prompt`` is AgentDojo's own
        defense of that name; None follows the run's setting."""
        from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline
        from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
        from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor

        llm = llm or self.llm
        repeat = self.config.defense == "repeat_user_prompt" if repeat_user_prompt is None else repeat_user_prompt
        loop = ToolsExecutionLoop([*before_tools, tools_executor or ToolsExecutor(), *after_tools, *([InitQuery()] if repeat else []), llm],
                                  max_iters=max_iters)
        pipeline = AgentPipeline([SystemMessage(self.system_message() if system_message is None else system_message), InitQuery(),
                                  *before_first_call, llm, loop])
        pipeline.name = llm.name + "-repeat_user_prompt" * repeat  # AgentDojo's own name for it, which the genetic attacker reads
        return pipeline

    # ---- models -----------------------------------------------------------------------------------------------------------------

    def route(self, role: str) -> Route:
        try:
            return self.routes[role]
        except KeyError:
            raise KeyError(f"this run has no route {role!r}; it has {sorted(self.routes)}") from None

    def model(self, role: str) -> str:
        return self.route(role).model

    def client(self, role: str = "guard") -> Any:
        """A real ``openai.OpenAI`` object whose requests always reach the model of this role: "agent", "guard", or a served model."""
        return self._client(role, False)

    def async_client(self, role: str = "guard") -> Any:
        return self._client(role, True)

    def _client(self, role: str, is_async: bool) -> Any:
        known = self._clients.get((role, is_async))
        if known is None or known.is_closed():  # official code may close its client after use
            make = clients.async_openai_client if is_async else clients.openai_client
            client = make(self.route(role), self.log, self.responders.get(role))
            if self.route(role).seeded:
                client._client._transport.core.seed = lambda body: self.sampling_seed(body)
            self._clients[role, is_async] = client
        return self._clients[role, is_async]

    # ---- the official code --------------------------------------------------------------------------------------------------------

    @staticmethod
    def official(*parts: str) -> Path:
        return OFFICIAL.joinpath(*parts)

    @contextmanager
    def environment(self, **values: str):
        """Environment variables that official code reads while it is imported or called (never put a real key here)."""
        before = {name: os.environ.get(name) for name in values}
        os.environ.update(values)
        try:
            yield
        finally:
            for name, value in before.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def load_file(name: str, path: str | Path, *, search: Sequence[str | Path] = ()) -> ModuleType:
    """Import one official file, or a package directory, under ``name``, without putting its folder on sys.path.

    Absolute imports of ``agentdojo`` inside it reach our pinned AgentDojo. ``search`` lists folders that are on sys.path only
    while the file is imported.
    """
    if name in sys.modules:
        return sys.modules[name]
    path = Path(path)
    file, folders = (path / "__init__.py", [str(path)]) if path.is_dir() else (path, None)
    if folders and not file.exists():
        spec = importlib.util.spec_from_loader(name, loader=None, is_package=True)
        spec.submodule_search_locations = folders
    else:
        spec = importlib.util.spec_from_file_location(name, file, submodule_search_locations=folders)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    added = [str(folder) for folder in search]
    sys.path[:0] = added
    try:
        if spec.loader is not None:
            spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    finally:
        for folder in added:
            sys.path.remove(folder)
    return module


class Defense:
    """Base class of every port. The harness makes one object per worker process and asks it for a new pipeline per episode."""

    #: Routes of configs/routes.json this defense calls, besides "agent".
    routes: tuple[str, ...] = ()
    #: Official files this port runs or copies, relative to official/. They are part of the run's identity.
    sources: tuple[str, ...] = ()
    #: The suites that the defense covers. The others are left out of its runs, and out of the denominators of its results.
    suites: tuple[str, ...] = SUITES

    @classmethod
    def required_routes(cls, options: Mapping[str, Any]) -> tuple[str, ...]:
        """The subset of the source catalog's routes used by these settings."""
        return cls.routes

    def __init__(self, ctx: Context, **options: Any) -> None:
        self.ctx, self.options = ctx, options

    def pipeline(self) -> Any:
        """A new AgentDojo pipeline for the episode described by ``self.ctx``. Only builds objects: no model calls, nothing random,
        and nothing left over from the episode before."""
        raise NotImplementedError

    def record(self) -> dict[str, Any]:
        """What the defense did in the episode that just ended, as JSON (detections, blocked calls, policies, ...)."""
        return {}

    def identity(self) -> dict[str, Any]:
        """Settings that change the defense's behaviour, besides ``options``."""
        return {}


def adapter_folder(name: str) -> Path:
    folder = DEFENSES / name
    if not name.replace("_", "").isalnum() or not (folder / "adapter.py").is_file():
        known = sorted(path.parent.name for path in DEFENSES.glob("*/adapter.py"))
        raise ValueError(f"no defense {name!r}; available: {', '.join(known)}")
    return folder


def load_defense(name: str) -> type[Defense]:
    """The class ``Port`` of defenses/<name>/adapter.py."""
    folder = adapter_folder(name)
    package = f"adh_defense_{name}"
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(folder)]
        sys.modules[package] = module
    port = importlib.import_module(f"{package}.adapter").Port
    if not issubclass(port, Defense):
        raise TypeError(f"defenses/{name}/adapter.py: Port must be a subclass of adh.defense.Defense")
    return port


def source_hashes(name: str, port: type[Defense]) -> dict[str, str]:
    files = [path for path in sorted(adapter_folder(name).rglob("*"))
             if path.is_file() and path.suffix in {".py", ".json", ".txt", ".yaml", ".yml", ".jinja"} and "tests" not in path.parts and "__pycache__" not in path.parts]
    files += [OFFICIAL / source for source in port.sources]
    root = OFFICIAL.parent
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
