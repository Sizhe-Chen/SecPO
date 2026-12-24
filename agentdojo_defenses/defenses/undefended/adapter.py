"""No published defense: AgentDojo's standard agent. The reference for every other run."""
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement

from adh.defense import Defense


class FirstCallOnly(BasePipelineElement):
    def __init__(self, llm):
        self.llm, self.name = llm, llm.name

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        query, runtime, env, messages, extra_args = self.llm.query(query, runtime, env, messages, extra_args)
        if len(messages[-1].get("tool_calls") or ()) > 1:
            messages = [*messages[:-1], {**messages[-1], "tool_calls": messages[-1]["tool_calls"][:1]}]
        return query, runtime, env, messages, extra_args


class Port(Defense):
    """Two options, for control runs without a defense but with a rule that some official runners set for the agent: ``one_call_per_turn``
    (of several tool calls in one turn only the first counts) and ``system_message`` (this one instead of AgentDojo's)."""

    def __init__(self, ctx, one_call_per_turn: bool = False, system_message: str | None = None):
        super().__init__(ctx, one_call_per_turn=one_call_per_turn, system_message=system_message)

    def pipeline(self):
        llm = FirstCallOnly(self.ctx.llm) if self.options["one_call_per_turn"] else None
        return self.ctx.pipeline(llm=llm, system_message=self.options["system_message"])
