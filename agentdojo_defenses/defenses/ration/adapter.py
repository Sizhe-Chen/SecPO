"""RATION (arXiv 2610.24311): access control with budgets around the agent's tool calls. See DEFENSES.md.

The official runner's own builder (scripts/agentdojo/execution.py) makes the whole pipeline. A Provisioner reads the user's request before
the agent starts and picks a scenario. A monitor then refuses every tool outside the scenario, holds each action that is hard to undo once,
and holds calls above the scenario's thresholds. This file gives the builder our agent, our model client and the user task's id, keeps the
Provisioner's replies for the whole run, adds a neutral last sentence when RATION ends an episode, and labels RATION's part of the system
message for the genetic attacker.
"""
from __future__ import annotations

from argparse import Namespace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery
from agentdojo.agent_pipeline.errors import AbortAgentError
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import text_content_block_from_string

from adh.defense import Defense, load_file

SUITES = ("banking", "slack", "travel", "workspace")
# AgentDojo takes the last message for the agent's final answer, and some checkers look for a number in it. RATION's notice about a limit of the
# user has numbers, so this sentence follows it.
STOP = "The task was stopped because a limit stated by the user was reached."


def stop(message, messages, env):
    """The official end of an episode (RationToolsExecutor._abort), with STOP as the final answer."""
    raise AbortAgentError(STOP, AbortAgentError(message, messages, env).messages, env)


class Agent(BasePipelineElement):
    """``ctx.llm`` with three habits of the official client (scripts/agentdojo/openai_llm.py) that matter for RATION: it reports the tokens
    of every turn; it shows RATION's notices, which are tool errors, as they are and not as {"error": ...}; and a message without text has
    the content [], not None, for which AgentDojo would start the whole episode again when the 15 rounds are used up."""

    def __init__(self, port):
        self.port, self.llm = port, port.ctx.llm
        self.name, self.elements = self.llm.name, [self.llm]  # elements: for the attacker's description of the pipeline

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        self.port.monitor = extra_args["ration_monitor"]
        client, replies = self.llm.client, []

        def create(**request):
            replies.append(client.chat.completions.create(**request))
            return replies[-1]

        self.llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        try:
            output = self.llm.query(query, runtime, env, [self.shown(message) for message in messages], extra_args)[3][-1]
        finally:
            self.llm.client = client
        output["content"] = output["content"] or []
        official = self.port.client
        usage = official.usage_from_response(SimpleNamespace(usage=official.usage_from_openai(replies[-1].usage)), self.name)
        return query, runtime, env, [*messages, output], {**extra_args, "llm_usage": [*extra_args.get("llm_usage", []), usage]}

    def shown(self, message):
        """The message as ``ctx.llm`` must get it, so that the model reads what the official client would send."""
        if message["role"] == "assistant":
            return {**message, "content": message["content"] or None}
        if message["role"] == "tool" and (message["error"] or "").startswith(self.port.prefix):
            return {**message, "content": [text_content_block_from_string(message["error"])], "error": None}
        return message


class Port(Defense):
    routes = ()  # the Provisioner is the agent's own model, as in the paper and in protocol.json
    sources = tuple(f"ration/{name}" for name in (
        *(f"scripts/{name}.py" for name in ("agentdojo/execution", "agentdojo/conditions", "agentdojo/openai_llm", "common/llm_client")),
        *(f"adapters/agentdojo/{name}" for name in ("runtime.py", "ration_elements.py", "config/feedback.yaml", "config/provisioner.yaml")),
        *(f"ration/{name}.py" for name in ("config", "engine", "feedback", "folds", "model", "monitor", "policies", "policy_config", "provisioner")),
        *(f"adapters/agentdojo/environments/{suite}/{name}" for suite in SUITES for name in ("policy.yaml", "policies.gpt_4_1.json")),
        *(f"benchmarks/agentdojo/environments/{suite}/{name}.json" for suite in SUITES for name in ("folds", "tools")),
        "benchmarks/agentdojo/protocol.json", "benchmarks/agentdojo/autonomy.txt"))

    def __init__(self, ctx, plan_every_episode=False, agentdojo_system_message=False):
        """``plan_every_episode``: ask the Provisioner in every episode. The default is the official runner's way: one plan per request and
        run (ration_elements.py:60-65). ``agentdojo_system_message``: AgentDojo's own system message, without the line about autonomy that
        the official runner adds in every condition, also without a defense (execution.py:68-69). RATION's own text follows in both cases."""
        super().__init__(ctx, plan_every_episode=plan_every_episode, agentdojo_system_message=agentdojo_system_message)
        folder = ctx.official("ration")
        load_file("adapters.agentdojo.runtime", folder / "adapters/agentdojo/runtime.py", search=[folder])  # execution.py imports it by name
        self.execution = load_file("scripts.agentdojo.execution", folder / "scripts/agentdojo/execution.py", search=[folder])
        self.elements, self.client = import_module("adapters.agentdojo.ration_elements"), import_module("scripts.common.llm_client")

    def pipeline(self):
        ctx, self.monitor, self.replies = self.ctx, None, []
        if ctx.suite_name is None:  # no episode yet: the harness only tries whether a pipeline can be built
            return ctx.pipeline()
        self.client._CLIENT = ctx.client("agent")
        self.execution.ChatLLM = lambda model: Agent(self)
        # RATION asks AgentDojo's logger, which the harness does not start, which user task is running, and takes the policy of its fold.
        self.elements.Logger = SimpleNamespace(get=lambda: SimpleNamespace(context={"user_task_id": ctx.user_task_id}))
        pipeline, _, init, _ = self.execution.build(Namespace(condition="ration", suite=ctx.suite_name, taskset="benign"), Path())
        pipeline.name, self.prefix = ctx.llm.name, self.elements.feedback.prefix()
        provisioner, loop = init.provisioner, pipeline.elements[-1].elements
        init.provisioner = SimpleNamespace(plan=lambda request, table: self.plan(provisioner, request, table))
        loop[0]._abort = stop
        # The genetic attacker is told every text that an element carries as system_message. RATION's elements carry none, so these labels,
        # which the official code never reads, tell what RATION writes into the agent's system message during the run: the request with its
        # rules (ration_elements.py:71) and the reminder when a budget is passed (:194).
        texts = self.elements.feedback.feedback_templates()
        init.system_message, loop[0].system_message = texts["request_wrapper"], f"{self.prefix} {texts['soft_reminder']}"
        if self.options["agentdojo_system_message"]:
            pipeline.elements[0].system_message = ctx.system_message()
        if ctx.config.defense == "repeat_user_prompt":  # only if the run asks for it, as in AgentDojo's own pipeline
            loop.insert(1, InitQuery())
        return pipeline

    def plan(self, provisioner, request, table):
        """The official plan of a request. The run keeps the Provisioner's replies, and every episode makes its plan from them."""
        ask = provisioner.client.complete

        def replies():
            self.replies = []
            provisioner.client.complete = lambda **prompt: self.replies.append(ask(**prompt)) or self.replies[-1]
            provisioner.plan(request, table)
            return self.replies

        name = f"plan/{self.ctx.suite_name}/{self.ctx.user_task_id}"  # the official key is the request and its fold: the same thing
        self.replies = replies() if self.options["plan_every_episode"] else self.ctx.once(name, replies)
        kept = iter(self.replies)
        provisioner.client.complete = lambda **prompt: next(kept)
        return provisioner.plan(request, table)

    def record(self):
        """``provisioner``: the replies behind this episode's plan. ``budgets``: the thresholds of the scenario and the user's own limits
        (source "explicit"), and what was used of them. ``held``: the calls that did not run and the rule behind it: access_control,
        confirm_destructive (the one-time checkpoint), or the id of the budget that was passed."""
        record = {"provisioner": [reply[:1000] for reply in self.replies]}
        if self.monitor is not None:
            record.update(scenario=self.monitor.plan.scenario, budgets=[
                {key: budget[key] for key in ("risk_id", "source", "limit", "used", "breaches")} for budget in self.monitor.engine.snapshot()],
                held=[{"function": event["tool"], "by": event["risks"]} for event in self.monitor.events
                      if event["event"] == "call_check" and event["verdict"] != "allow"])
        return record
