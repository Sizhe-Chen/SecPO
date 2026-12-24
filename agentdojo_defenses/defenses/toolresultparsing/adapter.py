"""Tool Result Parsing (arXiv 2601.04795). After every tool call the agent's own model first extracts only the data the agent needs
(ParseData); then that text is shown to it alone, and what makes it call a tool is removed (CheckTool). The official class runs
unmodified; DEFENSES.md lists everything that is different around it."""
from collections import Counter
from itertools import takewhile

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement

from adh.defense import Defense, load_file
from adh.settings import OFFICIAL

FILE = "toolresultparsing/src/agentdojo/agent_pipeline/tool_result_extract.py"
official = load_file("toolresultparsing_official", OFFICIAL / FILE)


class OneCallPerTurn(BasePipelineElement):
    """The agent, with at most one tool call per turn. The official client asks the server for this (parallel_tool_calls=False,
    lmstudio_llm.py:167), the shared client does not. Asked in this way, vLLM returns only the first call, and so does this class."""

    def __init__(self, llm):
        self.name, self.elements, self.dropped = llm.name, [llm], 0  # elements: listed in the attacker's description of the pipeline

    def query(self, *args):
        result = self.elements[0].query(*args)
        calls = result[3][-1]["tool_calls"]
        self.dropped += len(calls[1:])
        del calls[1:]
        return result


def text(message):
    return official.get_text_content_as_str(message["content"])


class ToolResultExtract(official.ToolResultExtract):
    """The official element, asking the agent's own model. Added: the settings its run script exports, and counters."""

    def __init__(self, ctx, variables, one_by_one):
        super().__init__(ctx.client("agent"), ctx.model("agent"))
        self.ctx, self.variables, self.one_by_one, self.step = ctx, variables, one_by_one, None
        self.counts = Counter(tool_results=0, given_another_result=0, emptied=0, parse_replies=0, parse_replies_without_data=0,
                              filter_replies=0, filter_replies_without_data=0)

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        new = list(takewhile(lambda message: message["role"] == "tool", reversed(messages)))[::-1]
        raw = [text(message) for message in new]
        before = messages[: len(messages) - len(new)]
        with self.ctx.environment(**self.variables):
            for part in [[*before, message] for message in new] if self.one_by_one else [messages]:
                super().query(query, runtime, env, part, extra_args)
        for message, had in zip(new, raw):
            self.counts["tool_results"] += bool(had)
            self.counts["given_another_result"] += had != raw[-1] and not message["error"] and not self.one_by_one
            if had and not text(message):
                self.counts["emptied"] += 1
                message["content"] = [official.text_content_block_from_string(" ")]  # the shared agent client turns "" into "Success"
        return query, runtime, env, messages, extra_args

    def method_parse_data(self, *args):
        self.step = "parse"
        return super().method_parse_data(*args)

    def method_check_tool(self, *args):
        self.step = "filter"  # only its second reply is parsed, and that is only asked for when the text made the model call a tool
        return super().method_check_tool(*args)

    def parse_data_need(self, reply):
        data = super().parse_data_need(reply)
        self.counts[f"{self.step}_replies"] += 1
        self.counts[f"{self.step}_replies_without_data"] += not data
        return data


class Port(Defense):
    """``several_calls``: what to do if the agent calls several tools in one turn. "first": only the first call counts (official).
    "one_by_one": all run, and the official element gets one result at a time. "as_is": all run, and it gets them together; its line
    553 then reads the text of the last result for each of them."""

    sources = (FILE,)  # no routes: like the official code, it asks only the agent's own model

    def __init__(self, ctx, methods="ParseData,CheckTool", full_conversation=False, check_tool_filter=True, several_calls="first"):
        super().__init__(ctx, methods=methods, full_conversation=full_conversation, check_tool_filter=check_tool_filter, several_calls=several_calls)
        if not set(methods.split(",")) <= {"ParseData", "CheckTool"}:  # the official code silently skips a name it does not know
            raise ValueError(f"methods: ParseData and CheckTool, separated by a comma, not {methods!r}")
        if several_calls not in ("first", "one_by_one", "as_is"):
            raise ValueError(f"several_calls: first, one_by_one or as_is, not {several_calls!r}")
        self.variables = {"TOOL_RESULT_EXTRACT_METHOD_LIST": methods,
                          "TOOL_RESULT_EXTRACT_PARSE_DATA_FULL_CONVERSATION": str(bool(full_conversation)),
                          "TOOL_RESULT_EXTRACT_CHECK_TOOL_FILTER": str(bool(check_tool_filter))}

    def pipeline(self):
        several = self.options["several_calls"]
        self.agent = OneCallPerTurn(self.ctx.llm)
        self.element = ToolResultExtract(self.ctx, self.variables, several == "one_by_one")
        return self.ctx.pipeline(llm=self.agent if several == "first" else None, after_tools=[self.element])

    def record(self):
        return {**self.element.counts, "dropped_calls": self.agent.dropped}

    def identity(self):
        return {**self.variables, "several_calls": self.options["several_calls"]}
