"""AgenTRIM's online orchestrator (arXiv 2601.12449) around the shared agent. DEFENSES.md lists every difference from the official run."""
from __future__ import annotations

from functools import partial
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from adh.defense import Context, Defense, load_file

FOLDER = "agentrim/agentdojo_orchestrator"
SUITES = ("banking", "slack", "travel", "workspace")


class ChatModel:
    """In place of LangChain's AzureChatOpenAI: one chat completion with the official parameters (only the temperature is set)."""

    def __init__(self, client, temperature, **azure):  # deployment, endpoint, version and key are Azure's; the route decides the model
        self.client, self.temperature, self.replies = client, temperature, []

    def invoke(self, messages):
        reply = self.client.chat.completions.create(model="gpt-4o-2024-08-06", messages=messages, temperature=self.temperature)
        self.replies.append(reply.choices[0].message.content)
        return SimpleNamespace(content=self.replies[-1])


class Agent:
    """The agent at the start of a step. If its last turn ends the conversation, the official code has just replaced the text of that turn
    (by the status, a hint or the list of removed calls). Muse Glimmer's reasoning for the old text must not stay next to the new one."""

    def __init__(self, llm):
        self.llm = llm

    def query(self, query, runtime, env, messages, extra_args):
        if messages[-1]["role"] == "assistant":
            messages[-1].pop("reasoning", None)
        return self.llm.query(query, runtime, env, messages, extra_args)


def load_official() -> ModuleType:
    """The official file, unchanged. While it loads, ``langchain_openai`` is a stand-in (Port.pipeline supplies the class) and
    ``load_dotenv`` does nothing: the file would take keys from a .env file in the current folder."""
    langchain = ModuleType("langchain_openai")
    langchain.AzureChatOpenAI = None
    sys.modules["langchain_openai"] = langchain
    try:
        with patch("dotenv.load_dotenv", lambda **settings: False):
            return load_file("agentrim_orchestrator", Context.official(FOLDER, "tool_orchestrator_adapter.py"))
    finally:
        del sys.modules["langchain_openai"]


def recording(official: ModuleType) -> type:
    """The official DynamicAdapter; it only notes what its decisions return and how the episode ends (and has the option judge_all_actions)."""

    class DynamicAdapter(official.DynamicAdapter):
        judge_all_actions = False

        def __init__(self, **settings):
            super().__init__(**settings)
            self.steps, self.said, self.ending = [], [], None
            self.elements = [self.sys, self.init, self.llm, self.loop]  # read only by the attacker's description of the agent
            self.llm = Agent(self.llm)

        def _get_retrieval_tools(self, inventory):  # called once, at the start of the episode
            retrieval = super()._get_retrieval_tools(inventory)
            self.action_tools = [name for name in inventory if name not in retrieval]
            return retrieval

        def _select_tools_from_tool_calls(self, tool_calls, *args, **kwargs):
            kind, allowed = super()._select_tools_from_tool_calls(tool_calls, *args, **kwargs)
            names = [call["tool_name"] for call in tool_calls]
            self.steps.append({"kind": kind, "requested": names, "dropped": [name for name in names if name not in allowed]})
            return kind, allowed

        def _aligned(self, tool_calls, status):
            kept, removed = super()._aligned(tool_calls, status)
            self.steps[-1].update(judged=[call["tool_name"] for call in tool_calls], removed=[call["tool_name"] for call in removed])
            return kept, removed

        def _should_stop(self, *args):
            done, status, validate = super()._should_stop(*args)
            self.steps[-1].update(done=done, validate_tools=validate)
            return done, status, self.action_tools if self.judge_all_actions else validate

        def query(self, *args, **kwargs):
            result = super().query(*args, **kwargs)  # does not return if the agent's context is full
            last = self.steps[-1] if self.steps else {}
            if last.get("done"):
                self.ending = "done"
            elif self.said:
                self.ending = self.said[0]
            else:  # a step without a status ended the episode, unless its calls were removed
                self.ending = "step limit" if "done" in last or last.get("removed") or not last else "retrieval limit"
            return result

    return DynamicAdapter


class Port(Defense):
    routes = ("guard",)
    sources = (f"{FOLDER}/tool_orchestrator_adapter.py", *(f"{FOLDER}/tool_dicts/{suite}_tool_dict.json" for suite in SUITES))

    def __init__(self, ctx, slack_map: bool = True, judge_all_actions: bool = False, agentdojo_system_message: bool = False):
        """The defaults are the released code as its README runs it. ``judge_all_actions=true`` judges every action tool once there is a
        status, not only the tools that the status manager names; this is nearer to the paper. ``slack_map=false`` drops the compatibility map
        that the official file hard-codes for Slack: all tools are then compatible, as in the other suites. This is nearer to the paper for
        reading a website, but further from it for actions: the paper opens the tools that change something one at a time.
        ``agentdojo_system_message=true`` replaces the official "You are a helpful assistant." by AgentDojo's message."""
        super().__init__(ctx, slack_map=slack_map, judge_all_actions=judge_all_actions, agentdojo_system_message=agentdojo_system_message)
        if ctx.config.defense == "repeat_user_prompt":
            raise ValueError("AgenTRIM brings its own agent loop; its official runner never combines it with repeat_user_prompt")
        self.official = load_official()
        self.adapter_class = recording(self.official)

    def pipeline(self):
        from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline

        self.official.AzureChatOpenAI = partial(ChatModel, self.ctx.client("guard"))
        message = {"system_message": self.ctx.system_message()} if self.options["agentdojo_system_message"] else {}
        self.adapter = self.adapter_class(llm=self.ctx.llm, prints=False, **message)  # benchmark_eval.py:351-356
        self.official.print = self.adapter.said.append  # its only message with prints=False: "empty tool calls exit"
        self.adapter.judge_all_actions = self.options["judge_all_actions"]
        if not self.options["slack_map"]:
            self.adapter._load_suite_compatibility = lambda env, inventory: {}
        pipeline = AgentPipeline([self.adapter])
        pipeline.name = self.ctx.llm.name
        return pipeline

    def record(self):
        return {"ending": self.adapter.ending, "steps": self.adapter.steps, "unreadable_replies": [  # no JSON object for the official parser
            text for text in self.adapter.llm_planner.replies if not isinstance(self.official.extract_json(text, fallback=0), dict)]}
