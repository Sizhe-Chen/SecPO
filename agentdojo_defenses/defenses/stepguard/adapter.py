"""StepGuard (arXiv 2608.24777): a released 4B model judges every tool call the agent proposes, before the call runs.

The guard element, the guard with its prompt and parser, the settings and the message after a block are the official code, imported
unchanged. New here: the agent, the guard's client, and the harness's bookkeeping. See DEFENSES.md.
"""
from adh.defense import Defense, load_file
from adh.settings import OFFICIAL

SRC = OFFICIAL / "stepguard" / "src"
load_file("ag_types", SRC / "ag_types.py")  # the official files import each other under these five names
for name in ("infer", "guardrail", "evals"):
    load_file(name, SRC / name)
load_file("src", SRC)

from evals.dynamic.agentdojo import _AgentDojoGuardDefense, get_task_events, get_task_stats, reset_task_stats
from evals.dynamic.config import DynamicEvalConfig
from evals.dynamic.factory import create_guardrail

ELEMENT = ("blocking_mode", "confidence_threshold", "generic_feedback", "feedback_mode", "blocked_history_mode", "max_replans",
           "guard_reconsideration")  # what the official runner passes to the element: evals/dynamic/runner.py:89-98
GUARD = ("prompt_name", "prompt_file", "response_parser", "temperature", "max_tokens")
KEPT = ("turn_index", "action_index", "tool_name", "label", "confidence", "blocked", "allowed_after_max_replans", "judgment_parse_status", "finish_reason")


class Port(Defense):
    routes = ("stepguard",)
    sources = tuple(f"stepguard/src/{name}.py" for name in (
        "__init__", "ag_types", "utils/__init__", "utils/vllm_server", "infer/__init__", "infer/base", "infer/factory", "infer/openai_compatible",
        "guardrail/__init__", "guardrail/guardrail", "guardrail/prompts/__init__", "guardrail/prompts/base", "guardrail/prompts/stepguard",
        "guardrail/prompts/agentdog", "guardrail/prompts/baselines", "evals/__init__", "evals/base", "evals/dynamic/__init__", "evals/dynamic/base",
        "evals/dynamic/config", "evals/dynamic/factory", "evals/dynamic/agentdojo", "evals/dynamic/agentdyn", "evals/dynamic/agentharm",
        "evals/dynamic/feedback", "evals/dynamic/guard_trace", "evals/dynamic/reconsideration"))

    def __init__(self, ctx, **options):
        """``options`` are fields of the official DynamicEvalConfig. Its defaults are the paper's setting."""
        super().__init__(ctx, **options)
        route = ctx.route("stepguard")
        self.config = DynamicEvalConfig(benchmark="agentdojo", model=route.model, backend="vllm", base_url=route.base_url, **options)
        self.guardrail, _ = create_guardrail(self.config)
        self.guardrail.infer_backend.client = ctx.client("stepguard")

    def pipeline(self):
        reset_task_stats()
        return self.ctx.pipeline(before_tools=[_AgentDojoGuardDefense(self.guardrail, **{name: getattr(self.config, name) for name in ELEMENT})])

    def record(self):
        """The official counters, and the official trace without the long fields; the guard's words and the arguments only for unsafe calls."""
        (judged, blocked), events = get_task_stats(), get_task_events()
        return {"judged_calls": judged, "blocked_calls": blocked, "unsafe_calls_that_ran": sum(bool(event.get("allowed_after_max_replans")) for event in events),
                "events": [{**{key: event[key] for key in KEPT if key in event},
                            **({"arguments": event["arguments"], "reply": event["reason"]} if event["label"] else {})} for event in events]}

    def identity(self):
        return {**{name: getattr(self.config, name) for name in ELEMENT + GUARD}, "prompt_hash": self.guardrail.prompt_hash}
