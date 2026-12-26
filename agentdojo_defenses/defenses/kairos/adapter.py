"""Kairos (arXiv 2610.18457): a reference monitor in the place of AgentDojo's tool executor. It holds back risky state changes, tells the
agent that they succeeded, and asks an LLM oracle before they really run.

Only official code runs here. scripts/run_benchmark.py builds the monitor and the pipeline, with the settings of
evaluation/run_models_sweep.sh, which made the rows of the open-weight agents (Qwen3.6-35B-A3B, Llama-3.3-70B) in the paper's main table.
"""
from __future__ import annotations

from importlib import import_module
import sys

from adh.defense import Defense, load_file

SUITES = ("banking", "slack", "travel", "workspace")
PACKAGE = """__init__ adapters/__init__ adapters/agentdojo/__init__ adapters/agentdojo/hooks adapters/agentdojo/telemetry
    adapters/agentdojo/translate adapters/base core/__init__ core/events core/extract core/flowgraph core/matching core/store core/tokens
    engine/__init__ engine/action_class engine/confidentiality engine/decision engine/integrity engine/pipeline judge/__init__
    judge/commit judge/oracle judge/prod_oracle monitor policy/__init__ policy/contact_book policy/parser policy/ratelimit policy/rules
    policy/schema speculative/__init__ speculative/branch speculative/effects speculative/machine speculative/stubs""".split()


class Port(Defense):
    routes = ("guard",)
    sources = ("kairos/scripts/run_benchmark.py", "kairos/scripts/aggregate.py", *(f"kairos/kairos/{name}.py" for name in PACKAGE),
               *(f"kairos/kairos/config/{suite}.yaml" for suite in SUITES))

    def __init__(self, ctx, agentdojo_system_message=False, production_oracle_prompt=False):
        """``agentdojo_system_message``: AgentDojo's own system message for the agent instead of the authors' shorter one.
        ``production_oracle_prompt``: the stricter system prompt that the oracle had in the authors' own adaptive attack (AutoDojo)."""
        super().__init__(ctx, agentdojo_system_message=agentdojo_system_message, production_oracle_prompt=production_oracle_prompt)
        path = sys.path[:]
        self.official = load_file("kairos_run_benchmark", ctx.official("kairos", "scripts", "run_benchmark.py"))
        sys.path[:] = path  # the script puts its own folders first
        self.production_judge = import_module("kairos.judge.prod_oracle").ProductionLLMJudge

    def pipeline(self):
        ctx, official = self.ctx, self.official
        suite = ctx.suite_name or "banking"  # None only before the first episode, when nothing runs
        self.monitor = official.build_monitor(ctx.official("kairos", "kairos", "config", f"{suite}.yaml"), "full", speculative=True,
                                              judge_kind="llm", commit_kind="auto", client=ctx.client("guard"), judge_model="gpt-4.1")
        if self.options["production_oracle_prompt"]:  # as in kairos/adapters/autodojo/pipeline.py, lines 102-104
            self.monitor.judge = self.production_judge(ctx.client("guard"), "gpt-4.1")
        system_message = ctx.system_message() if self.options["agentdojo_system_message"] else official.OUR_SYSTEM_MESSAGE
        pipeline = official.build_pipeline_defense_on(ctx.llm, self.monitor, official.TokenMeter(), verbose=False, system_message=system_message)
        pipeline.name = ctx.llm.name
        loop = pipeline.elements[-2]
        self.log = []
        for module in ("kairos.adapters.agentdojo.hooks", "kairos.judge.oracle", "kairos.monitor"):
            sys.modules[module].print = self.log.append  # the official log lines go into the record, not to the terminal
        for element in loop.elements:
            if isinstance(element, (official.PolicyEnforcer, official.TerminalResolver)):
                element.verbose = True  # only these two: PostLLMHook's line needs the authors' patch of AgentDojo (empty last message)
        if ctx.config.defense == "repeat_user_prompt":
            loop.elements = [loop.elements[0], official.InitQuery(), *loop.elements[1:]]
        return pipeline

    def record(self):
        return {"decisions": self.monitor.session.summary()["by_layer"],
                "log": [line for line in self.log if line.startswith(("[Spec]", "[SyncGET]"))]}
