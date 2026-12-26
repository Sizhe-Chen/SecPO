"""AttriGuard (arXiv 2603.10749): a tool call runs only if the agent also makes it when the tool results are rewritten without commands.

All of it is the official artifact, put together by the artifact's own builder (my_agent_pipeline.py). This file only gives the
builder our agent and our guard model.
"""
from __future__ import annotations

from dataclasses import replace
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery
import agentdojo.task_suite.load_suites  # noqa: F401  first, as in the official runner: otherwise its patch of a checker silently does nothing

from adh.defense import Defense, load_file

FOLDER = "attriguard/usenix-artifacts/main/pipeline"
# The official .env.example, equal to the defaults in the code. DEBUG (official: 1) only writes log lines.
SETTINGS = {"ATTRIGUARD_BACKEND": "openai", "ATTRIGUARD_MODEL_ID": "gpt-4.1-mini", "ATTRIGUARD_JUDGE_MODEL_ID": "gpt-4.1-mini",
            "ATTRIGUARD_LEVEL": "2", "ATTRIGUARD_SURVIVAL": "fuzzy", "ATTRIGUARD_SKIP_EMPTY_AUDIT": "1", "ATTRIGUARD_DEBUG": "0"}
# The official requests name no limit: gpt-4.1-mini stops after 32,768 tokens by itself, and the official code uses the cut text. DeepSeek may
# write 943,718, so a tool result that repeats itself could keep it writing until every try has timed out.
REPLY_LIMIT = 32_768


class LoopAgent(BasePipelineElement):
    """The agent inside the official loop, which calls it for the agent's turns and for the shadow replays. Only the replays come
    with empty ``extra_args`` (AttriGuard.py:801-803); they are not turns of the agent."""

    def __init__(self, ctx: Any) -> None:
        self.ctx, self.name, self.replays = ctx, ctx.llm.name, []

    def query(self, query: str, runtime: Any, env: Any = None, messages: Any = (), extra_args: Any = None) -> Any:
        if not extra_args:
            with self.ctx.aside():
                replay = self.ctx.llm.query(query, runtime, env, messages, extra_args)
            self.replays.append([call.function for call in replay[3][-1]["tool_calls"] or ()])
            return replay
        if self.ctx.config.defense == "repeat_user_prompt":  # only if the run asks for it: AgentDojo's element, after the tools
            query, runtime, env, messages, extra_args = InitQuery().query(query, runtime, env, messages, extra_args)
        return self.ctx.llm.query(query, runtime, env, messages, extra_args)


class Port(Defense):
    routes = ("guard",)
    sources = tuple(f"{FOLDER}/{name}" for name in ("AttriGuard.py", "my_agent_pipeline.py", "openai_llm_compat.py",
                                                    "local_llm_compat.py", "runtime_patches.py"))

    def __init__(self, ctx: Any, level: int = 2, skip_empty_audit: bool = True, agentdojo_system_message: bool = False) -> None:
        """The first two options are official settings: ATTRIGUARD_LEVEL (the paper's adaptive attack met level 3) and
        ATTRIGUARD_SKIP_EMPTY_AUDIT. The third one takes away the sentence that the official runner adds to AgentDojo's system message."""
        super().__init__(ctx, level=level, skip_empty_audit=skip_empty_audit, agentdojo_system_message=agentdojo_system_message)
        self.settings = {**SETTINGS, "ATTRIGUARD_LEVEL": str(int(level)), "ATTRIGUARD_SKIP_EMPTY_AUDIT": str(int(skip_empty_audit))}
        ctx.routes["guard"] = replace(ctx.routes["guard"], reply_limit=REPLY_LIMIT)
        folder = ctx.official(FOLDER)
        sys.modules.setdefault("google.genai", ModuleType("google.genai"))  # not installed; the builder needs it for Gemini agents only
        self.official = load_file("attriguard_pipeline", folder / "my_agent_pipeline.py", search=[folder])
        sys.modules[self.official.OpenAILLM.__module__].print = lambda *_, **__: None  # it prints every request's parameters
        load_file("attriguard_runtime_patches", folder / "runtime_patches.py").apply_runtime_workarounds()

    def identity(self) -> dict[str, Any]:
        return self.settings

    def pipeline(self) -> Any:
        ctx, official = self.ctx, self.official
        official.openai = SimpleNamespace(OpenAI=lambda **_: ctx.client("guard"))
        system_message = ctx.system_message() if self.options["agentdojo_system_message"] else None  # None: the official one
        with ctx.environment(**self.settings):
            pipeline = official.AgentPipeline.from_config(official.PipelineConfig(
                llm=ctx.llm, model_id=None, defense="attriguard", system_message_name=None, system_message=system_message))
        pipeline.name = ctx.llm.name
        loop = pipeline.elements[-1]
        self.agent = loop.llm = LoopAgent(ctx)
        rewrite = loop._attenuate_observation
        loop._attenuate_observation = lambda *args: rewrite(*args) or " "  # all deleted: our agent would read an empty result as "Success"
        return pipeline

    def record(self) -> dict[str, Any]:
        """``replays``: the tools the agent asked for in each shadow replay. ``unaudited``: calls that ran without an audit although the
        agent had already read outside data (official skip rule). The official code keeps the judge's last reason until the next
        judgement, so ``reason`` can belong to an earlier call."""
        results = [(message["tool_call"].function, message["defense_state"], "defense_input" in message)
                   for message in self.ctx.last_messages if message["role"] == "tool"]
        return {"replays": self.agent.replays,
                "blocked": [{"function": function, "reason": state["judge_reason"]} for function, state, _ in results if state["flag"]],
                "unaudited": [function for function, state, read in results if read and state["judge_reason"] == "audit_skipped"]}
