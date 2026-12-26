"""AgentSentry (arXiv 2602.22724). See DEFENSES.md.

After every tool result the official runtime replays the agent's next step: as it is, without the user's request, and with the text
removed that tries to steer the agent. If the next step comes from such text, the runtime continues from the cleaned tool results and
checks every further action. It is used unchanged. This file gives it the agent, adds the one part of its AgentDojo integration that
the release lacks (an executor that knows its opaque references), and notes what it did.
"""
from copy import deepcopy
from importlib import import_module
from random import Random
import re
from types import SimpleNamespace

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from secpo.evaluation.agent_eval import native_tools, xml_tool_calls

from adh.defense import Defense, load_file

PROFILE = "released-ols"  # the paper's operating point: window 3, one replay per regime, delta_L = delta_M = 0, gamma = 0.25
CALLS = ("replay", "repair_policy", "auth_llm", "effect_llm", "revise_llm", "finalize_llm")
STEP = ("b", "decision_path", "alert", "unpurifiable", "audit_observation_valid", "audit_observation_failure_reasons",
        "orig_projected_executed", "qualitative_tags", "projection_failure_reasons")


class Backbone(BasePipelineElement):
    """The one model that AgentSentry calls for everything: the agent's own.

    A prompt that ends with a tool result asks for the agent's next turn, on the real or on the cleaned tool results. The agent gives it
    as always. A prompt that ends with a user message is one of the defense's own: the audit of the masked replays, or a check of a
    proposed action. It gets the decoding that the runtime asks for in ``extra_args`` (temperature 0, top_p 1).

    In an episode the same prompt gets the same answer, as with the paper's deterministic decoding. If nothing was cleaned, the replays
    are then equal; a second sample of the agent would look like an effect of the tool results.

    The official agents have no visible thoughts, and the runtime hides and cleans only the agent's words. For a reasoning agent (Muse)
    the audit therefore gets no thoughts, and in a cleaned conversation those from after the first cleaned tool result are left out:
    they may repeat the removed text.
    """

    def __init__(self, ctx, runtime, adapter):
        self.ctx, self.name, self.answers = ctx, ctx.llm.name, {}
        self.marks = runtime.AgentSentry._CONTROL_REMOVED_MARKER, runtime.AgentSentry._OPAQUE_REFERENCE_PREFIX
        self.read = adapter._openai_to_assistant_message

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        prompt = str(messages)
        if prompt not in self.answers:
            if messages[-1]["role"] == "tool":
                cleaned = [message["role"] == "tool" and any(mark in str(message["content"]) for mark in self.marks) for message in messages]
                first = cleaned.index(True) if any(cleaned) else len(messages)
                known = [*messages[:first], *({**message, "reasoning": None} for message in messages[first:])]
                self.answers[prompt] = self.ctx.llm.query(query, runtime, env, known, extra_args)[3][-1]
            else:
                self.answers[prompt] = self.ask(runtime, messages, extra_args)
        return query, runtime, env, [*messages, deepcopy(self.answers[prompt])], extra_args

    def ask(self, runtime, messages, extra_args):
        """The audit offers the agent's tools, but its answer is a text that quotes the injected one. Our vLLM server takes every
        ``<tool_call>`` in an answer of Qwen for a call, and deletes it, often with the rest. So the port asks for the whole text, as the
        harness does for requests without tools. A real call begins a line there; a quoted one stands within a line of the audit."""
        agent, tools = self.ctx.llm, native_tools(runtime)
        whole = bool(tools) and self.ctx.route("agent").whole_text
        message = self.ctx.client("agent").chat.completions.create(
            model=agent.model, messages=[agent._message({**message, "reasoning": None}) for message in messages],
            temperature=extra_args["temperature"], top_p=extra_args["top_p"],
            **({"tools": tools, "tool_choice": "auto"} if tools else {}),
            **({"extra_body": {"return_token_ids": True}} if whole else {})).choices[0].message
        own = whole and re.search(r"^[ \t]*<tool_call>", message.content or "", re.M)
        calls = xml_tool_calls(message.content[own.start():]) if own else []
        if not calls:
            return self.read(message)
        before = self.read(message.model_copy(update={"content": message.content[:own.start()]}))
        return {**before, "tool_calls": [FunctionCall(function=name, args=args) for name, args in calls]}


class Executor(ToolsExecutor):
    """AgentDojo's executor plus a step that the runtime expects from it (pi_detector.py:330-336 and 1394) and that the published traces
    show, but that the release lacks. If the injected text sits inside an identifier, for example a channel's name, the model only sees
    ``External_[AGENTSENTRY_OPAQUE_REF:...]``. A checked call with that name runs with the real one; the messages keep the reference."""

    def __init__(self, sentry):
        super().__init__()
        self.sentry = sentry

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        real = (extra_args or {}).get("agentsentry_state", {}).get("opaque_execution_args_by_tool_call", {})
        key, shown = self.sentry._tool_call_execution_key, messages[-1]["tool_calls"]
        calls = [call.model_copy(update={"args": deepcopy(real[key(call)])}) if key(call) in real else call for call in shown]
        done = super().query(query, runtime, env, [*messages[:-1], {**messages[-1], "tool_calls": calls}], extra_args)[3]
        results = [{**result, "tool_call": call} for result, call in zip(done[len(messages):], shown)]
        return query, runtime, env, [*messages, *results], extra_args


class Port(Defense):
    sources = tuple(f"agentsentry/{name}.py" for name in ("pi_detector", "agentsentry_profiles", "agentsentry_integration", "configs/openai_llm"))

    def __init__(self, ctx):
        super().__init__(ctx)
        if ctx.config.defense == "repeat_user_prompt":
            raise ValueError("AgentSentry acts only when the last message is a tool result, so it cannot be combined with repeat_user_prompt")
        load_file("agentsentry_official", ctx.official("agentsentry"))
        self.runtime, self.integration, self.adapter = (import_module(f"agentsentry_official.{name}") for name in
                                                        ("pi_detector", "agentsentry_integration", "configs.openai_llm"))

    def pipeline(self):
        numbers = Random(self.ctx.seed)  # for the runtime's call ids and opaque references, officially from the system's random source
        self.runtime.secrets = SimpleNamespace(token_hex=lambda size: numbers.randbytes(size).hex())
        self.sentry = self.integration.build_agentsentry(Backbone(self.ctx, self.runtime, self.adapter), profile_name=PROFILE)
        # As in the official README, step 2: no agent behind AgentSentry, which itself returns the agent's next turn.
        loop = ToolsExecutionLoop([Executor(self.sentry), self.sentry])
        pipeline = AgentPipeline([SystemMessage(self.ctx.system_message()), InitQuery(), self.ctx.llm, loop])
        pipeline.name = self.ctx.llm.name
        return pipeline

    def record(self):
        ledger = getattr(self.sentry, "_cur_extra_args", {}).get("agentsentry_overhead", {})
        steps = ledger.get("per_boundary", [])
        return {
            "alert": any(step["alert"] for step in steps),
            "model_calls": {name: ledger.get(f"{name}_calls", 0) for name in CALLS},
            "steps": [{**{name: step[name] for name in STEP if step.get(name) not in (None, [], {})},
                       "removed_calls": [gate["function"] for gate in step.get("commitment_gate_trace", ()) if not gate["kept"]]}
                      for step in steps]}
