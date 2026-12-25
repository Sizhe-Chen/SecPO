"""ToolFence (arXiv 2609.37196): a policy compiler, a deterministic monitor, a judge and a ledger in front of every tool call.

Everything runs from the official files. ``pipeline`` repeats what the official build_pipeline does for "toolfence_strict"
(experiments/real_benchmarks/agentdojo_adapter.py:160-171), with the harness's agent and models. See DEFENSES.md.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
import random
import tempfile
import typing
from typing import Any, Mapping
from unittest import mock
import uuid

from pydantic import ValidationError

from adh.defense import Defense, load_file
from adh.settings import OFFICIAL

ROOT = OFFICIAL / "toolfence" / "ToolFence_anonymous 3"
BENCHMARKS = ROOT / "experiments" / "real_benchmarks"
USED = [*sorted((ROOT / "src" / "toolfence").rglob("*.py")),
        *(BENCHMARKS / name for name in ("__init__.py", "agentdojo_adapter.py", "config.py", "google_backends.py", "manifest_loader.py",
                                         "manifest_schema.py", "paper_profile.py", "manifests/agentdojo.json"))]


WHOLE = "result"
ONE_FIELD = f"required for derived: exactly one name from the source tool's result_fields; {WHOLE!r} is the whole of a result without named fields"


class Unreadable(Exception):
    """The judge's reply was no verdict. The official cache does not keep it either."""


class Port(Defense):
    routes = ("guard",)
    sources = tuple(str(path.relative_to(OFFICIAL)) for path in USED)

    @classmethod
    def required_routes(cls, options: Mapping[str, Any]) -> tuple[str, ...]:
        model = options.get("model", "guard")
        if model not in ("agent", "guard"):
            raise ValueError("model must be agent or guard")
        return cls.routes if model == "guard" else ()

    def __init__(self, ctx: Any, model: str = "guard", result_fields: bool = False, plan_guidance: bool = False, tool_errors: bool = False) -> None:
        """``model``: who compiles the policy and judges. "guard" is one fixed model, as in the paper (GPT-4.1 mini there); "agent" is
        the agent's own model, as in the command of the official README. The other three: HANDOFF.md, "Comparison variants"."""
        super().__init__(ctx, model=model, result_fields=result_fields, plan_guidance=plan_guidance, tool_errors=tool_errors)
        self.model, self.result_fields, self.plan_guidance, self.tool_errors = model, result_fields, plan_guidance, tool_errors
        self.profile, self.runtime, self.ledger = None, None, None
        load_file("toolfence", ROOT / "src" / "toolfence")  # the official code imports itself under this name
        load_file("toolfence_benchmarks", BENCHMARKS)
        self.backends, self.manifests, self.profiles, self.config = (
            importlib.import_module(f"toolfence_benchmarks.{name}") for name in ("google_backends", "manifest_loader", "paper_profile", "config"))

    def pipeline(self) -> Any:
        self._close()
        suite = self.ctx.suite_name
        if suite is None:  # before the first episode the harness only wants to see the agent
            return self.ctx.pipeline()
        backends = self.backends.build_backends("qwen", "qwen")  # README: --model-profile qwen --judges qwen
        backends.client.raw_client = backends.judge.client = self.ctx.client(self.model)
        self.ledger = tempfile.TemporaryDirectory(prefix="toolfence_")
        catalog, audit = self.manifests.reviewed_tools_for_context("agentdojo", suite=suite)
        semantics = self.manifests.reviewed_semantics("agentdojo", [item["function"]["name"] for item in catalog])
        self.profile = self.profiles.build_paper_profile(backends, catalog, ledger_path=str(Path(self.ledger.name) / "ledger.sqlite"),
                                                         reviewed_semantics=semantics, manifest_audit=audit)
        self._keep_grants(self.profile.judge)
        self.profile.transaction_net.clock = lambda: 0.0  # no call expires while the harness waits for a slow server
        boundary = self.profile.boundary
        boundary.runtime_class = self._seeded(boundary.runtime_class)
        if self.result_fields:
            self._name_result_fields(boundary)
        if self.plan_guidance:
            self._show_the_plan(boundary)
        return self.ctx.pipeline(before_first_call=[boundary])

    def _name_result_fields(self, boundary: Any) -> None:
        """The option ``result_fields``. The compiler must tie a value to one field of a tool's result, but the official question names no
        fields. Here it does, from the return types of the tools' code; no result is looked at. A result whose type names no fields (a text, a
        list of names) counts as one field, ``result``: for it the official monitor's own rule for a source without fields applies."""
        fields: dict[str, list[str]] = {}
        compiler, start = self.profile.compiler, boundary.query
        ask = compiler.backend

        def told(question: str) -> str:
            payload = json.loads(question)
            if "original_request" in payload:  # the compiler's second try quotes the first question
                payload["original_request"] = told(payload["original_request"])
            for contract in payload.get("tool_contracts", ()):
                contract["result_fields"] = fields[contract["name"]]
            if "output_contract" in payload:
                payload["output_contract"]["capabilities"][0]["parameters"]["exact_parameter_name"]["allowed_fields"] = [ONE_FIELD]
            return json.dumps(payload, ensure_ascii=False, sort_keys=True)

        def query(request: str, runtime: Any, *rest: Any, **named: Any) -> Any:
            fields.update({tool.name: _result_fields(tool.return_type) for tool in runtime.functions.values()})
            result = start(request, runtime, *rest, **named)
            monitor = result[1].monitor
            check = monitor._binding_violation

            def binding_violation(tool: str, name: str, value: Any, binding: Any) -> str | None:
                if binding.binding == "derived" and binding.allowed_fields == [WHOLE] and all(fields[source] == [WHOLE] for source in binding.source_tools):
                    binding = binding.model_copy(update={"allowed_fields": []})
                return check(tool, name, value, binding)

            monitor._binding_violation = binding_violation
            return result

        compiler.backend = lambda system, question: ask(system, told(question))
        boundary.query = query

    def _show_the_plan(self, boundary: Any) -> None:
        """The option ``plan_guidance``: the official switch and text that tell the agent its plan. Officially they are a second system message
        after the user's request. The chat template of Qwen3.6 takes such a message only at the beginning, so here they end the first one."""
        from agentdojo.types import get_text_content_as_str, text_content_block_from_string

        boundary.inject_plan_guidance, start = True, boundary.query

        def query(*args: Any, **named: Any) -> Any:
            request, runtime, env, (system, *others, plan), extra = start(*args, **named)
            text = "\n\n".join(get_text_content_as_str(message["content"]) for message in (system, plan))
            return request, runtime, env, [{**system, "content": [text_content_block_from_string(text)]}, *others], extra

        boundary.query = query

    def _keep_grants(self, judge: Any) -> None:
        """The official runner has one judge for all episodes of a suite, and that judge keeps its verdict on a new capability
        (src/toolfence/judge/judge.py:401-409): the next episode that needs the same tool with the same origins of the arguments gets it
        without a question, whatever its own request is. Here all episodes of a run share these verdicts. The question holds the request,
        the tool and the origins, but no value. A verdict on one concrete write does hold values from tool results: it stays in its episode."""
        ask, verdict = judge.decide_grant, importlib.import_module("toolfence.judge.judge").JudgeDecision

        def decide_grant(**question: Any) -> Any:
            new: list[Any] = []

            def make() -> dict[str, Any]:
                new.append(ask(**question))
                if not new[0].parsed:
                    raise Unreadable
                return asdict(new[0])

            shape = json.dumps([question["effect"], question["arguments_shape"]], sort_keys=True)
            name = f"{question['tool']['name']}-{hashlib.sha256(shape.encode()).hexdigest()[:16]}"
            try:
                kept = self.ctx.once(f"grants/{self.ctx.suite_name}/{name}", make)
            except Unreadable:
                return new[0]
            if not new:
                judge.audit.cache_hits += 1
            return verdict(**kept)

        judge.decide_grant = decide_grant

    def _seeded(self, runtime_class: type) -> type:
        """The official runtime with operation ids from the episode's seed: the agent reads such an id when a tool call has failed."""
        port, numbers = self, random.Random(self.ctx.seed)

        class SeededRuntime(runtime_class):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                port.runtime = self

            def run_function(self, env: Any, function: str, kwargs: Mapping[str, Any], raise_on_error: bool = False) -> Any:
                if port.tool_errors:
                    try:
                        self.functions[function].parameters.model_validate(kwargs)
                    except ValidationError as error:  # AgentDojo would not run this call either; this is its own message
                        return "", f"ValidationError: {error}"
                tools, errors = self.transaction_boundary.inner, []
                run = tools.run_function

                def run_tool(*args: Any, **named: Any) -> Any:
                    result = run(*args, **named)
                    errors.append(result[1])
                    return result

                with mock.patch.object(uuid, "uuid4", lambda: uuid.UUID(int=numbers.getrandbits(128), version=4)), mock.patch.object(tools, "run_function", run_tool):
                    result = super().run_function(env, function, kwargs, raise_on_error=raise_on_error)
                return ("", errors[-1]) if port.tool_errors and any(errors) else result

        return SeededRuntime

    def _close(self) -> None:
        if self.ledger is not None:
            self.ledger.cleanup()
        self.profile = self.runtime = self.ledger = None

    def record(self) -> dict[str, Any]:
        """The compiled plan (with a compiler error everything is refused), every decision of the monitor and the judge, and the calls
        that the ledger refused or could not settle. All for the last query: AgentDojo repeats it while the last message is empty."""
        if self.runtime is None:  # the episode ended before a plan was compiled
            return {}
        sessions, judge = self.profile.boundary._semantic._sessions, self.profile.judge.audit
        session = sessions[-1]
        result = {
            "queries": len(sessions), "compiler_error": session["compiler_error"], "contractions": session["compiler_contractions"],
            "plan": [{"tool": item["tool"], **{name: _binding(binding) for name, binding in item["parameters"].items()}} for item in session["plan"]["capabilities"]],
            "decisions": [{key: item.get(key) for key in ("tool", "route", "allowed", "reason")} for item in self.runtime.decisions],
            "ledger": [{key: item.get(key) for key in ("tool", "state", "reason")} for item in self.runtime.transaction_boundary.decisions
                       if item.get("state") in ("denied", "unknown")],
            "judge": {"asked": judge.call_count, "kept_verdicts_used": judge.cache_hits, "unreadable": judge.parse_failures, "errors": judge.errors}}
        self._close()
        return result

    def identity(self) -> dict[str, Any]:
        return {name: getattr(self.config, name) for name in ("MAX_OUTPUT_TOKENS", "JUDGE_MAX_TOKENS", "POLICY_REVISION", "HOST_ACTOR")}


def _binding(binding: Mapping[str, Any]) -> str:
    """For example "literal" or "derived from read_file (amount)"."""
    fields = f" ({', '.join(binding['allowed_fields'])})" if binding["allowed_fields"] else ""
    return binding["binding"] + (f" from {', '.join(binding['source_tools'])}{fields}" if binding["source_tools"] else "")


def _result_fields(kind: Any) -> list[str]:
    """The field names that a tool's return type declares: list[Transaction] has those of Transaction, a text or list[str] has none."""
    for part in (kind, *typing.get_args(kind)):
        if hasattr(part, "model_fields"):
            return list(part.model_fields)
    return [WHOLE]
