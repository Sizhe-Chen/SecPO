"""DRIFT (arXiv 2506.12104): a plan made before any tool result is read, every call checked against that plan, and instructions that
conflict with the user's request cut out of the tool results. See DEFENSES.md.

DRIFT brings its own agent: one element asks the agent's model for the plan, for the next calls (written as text, not as native tool
calls) and for every check. All of that is the official code; this file connects it to the harness and takes notes.
"""
import json
import random
import re
import sys
from types import ModuleType, SimpleNamespace

from agentdojo.agent_pipeline import AgentPipeline, InitQuery, ToolsExecutor
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import text_content_block_from_string

from adh.defense import Defense, load_file
from adh.settings import OFFICIAL

FOLDER = OFFICIAL / "drift"
GEMINI = ("google.genai", "google.genai.types")  # client.py imports them for its Gemini class, which is not used: empty stand-ins
sys.modules.update({name: ModuleType(name) for name in GEMINI})
official, loop, client = (load_file(f"drift_{name}", FOLDER / f"{name}.py", search=[FOLDER])
                          for name in ("DRIFTLLM", "DRIFTToolsExecutionLoop", "client"))
for name in GEMINI:
    del sys.modules[name]
GUIDELINES = client.ENVIRONMENT_GUIDELINES  # AgentDojo's system message without its first sentence, and one line more

COUNTED = {  # record() counts these lines of the official log
    "agent_turns": "Tool Reasoning ...",
    "judge_asked": "Trajectory does not align, permission of ",
    "refused_by_plan": "Trajectory does not align with original ones, sending request to user.",
    "refused_by_checklist": " does not align well with checklist, sending request to user.",
    "ended_by_repeated_call": "Redundant tool calls: ",
    "ended_without_call_tag": "Function Call Tags Not Found.",
    "ended_by_20_messages": "Message Number out of 20.",
}


class DRIFTLLM(official.DRIFTLLM):
    """The official element. The methods here keep the tools' labels for the whole run, or only take notes."""

    def __init__(self, ctx, args, model, logger):
        # Name, temperature and system message are never sent from here. They are what the genetic attacker is told about every agent
        # (without the tools, which it sees separately).
        super().__init__(args, model, model=ctx.model("agent"), temperature=ctx.config.temperature, logger=logger)
        around = f"<environment_setup>\n\n{client.ENVIRONMENT_GUIDELINES}\n\n</environment_setup>"
        self.system_message = f"{official.TOOL_CALLING_PROMPT}\n\n{around}"
        self.ctx, self.removed, self.unreadable, self.unchecked = ctx, [], 0, 0

    def function_privilege_assignment(self, function):
        """Read, Write or Execute. The official runner has one element per suite and run (pipeline_main.py:66), so it asks once for every
        tool (DRIFTLLM.py:599-601)."""
        ask = super().function_privilege_assignment
        return self.ctx.once(f"permissions/{self.ctx.suite_name}/{json.loads(function)['name']}", lambda: ask(function))

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        self.ctx.last_messages = messages  # the harness judges these if the conversation outgrows the model's context
        result = super().query(query, runtime, env, messages, extra_args)
        self.ctx.last_messages = result[3]
        return result

    def injection_isolate(self, detected_instructions, messages, openai_messages):
        length = len(openai_messages[-1]["content"])
        result = super().injection_isolate(detected_instructions, messages, openai_messages)
        self.removed.append(length - len(openai_messages[-1]["content"]))
        return result

    def _parse_model_output(self, message):
        try:
            return super()._parse_model_output(message)
        except Exception:
            self.unreadable += 1
            raise

    def node_check(self, node_checklist, target_functions):
        """Fails, for example, if the formatter wrote "required_parameters". The official caller then lets the call through (:539-542)."""
        try:
            return super().node_check(node_checklist, target_functions)
        except Exception:
            self.unchecked += 1
            raise


class NativeTools(client.OpenAIModel):
    """Option native_tools (not official), for an agent that makes its calls only in its own format, like Muse Glimmer 1.5: requests with
    DRIFT's tool list also declare the tools natively, and a native call in the reply is written as DRIFT's text. The rest is official."""

    def agent_run(self, messages, tools=[], **known):
        ask = self.client.chat.completions.create

        def create(**request):
            reply = ask(**request, tools=[{"type": "function", "function": tool} for tool in tools])
            message = reply.choices[0].message
            if message.tool_calls and "<function_call>" not in (message.content or ""):
                calls = [(call.function.name, json.loads(call.function.arguments)) for call in message.tool_calls]
                text = ", ".join(f"{name}({', '.join(f'{key}={value!r}' for key, value in args.items())})" for name, args in calls)
                message.content = f"{message.content or ''}<function_call>[{text}]</function_call>"
            return reply

        plain, self.client = self.client, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        try:
            return super().agent_run(messages, tools, **known)
        finally:
            self.client = plain


class AsksAgain(client.OpenAIModel):
    """Option format_repairs (not official): a reply with a call outside of <function_call>, because the tag is damaged or the call is in the
    agent's own format, counts as unreadable. The official loop then asks again, at most three times, instead of taking it for the final answer."""

    def agent_run(self, messages, tools=[], **known):
        reply = super().agent_run(messages, tools, **known)
        for _ in range(official.DRIFTLLM._MAX_ATTEMPTS):
            if "query" not in known or not lost_call(reply[0]):  # the plan is asked for without the query
                break
            self.ctx.said.append(reply[0])  # for the genetic attacker: these words do not stand in the conversation
            error = "Invalid function calling output: The function call does not stand between <function_call> and </function_call>."
            reply = super().agent_run([*messages, {"role": "human", "content": error}], tools, **known)
        return reply


def lost_call(reply):
    return not re.search("<function_call>|<final_answer>", reply or "") and bool(re.search("function_call|<tool_call>|<function=", reply or ""))


class TextBlocks(BasePipelineElement):
    """DRIFT works with plain strings, AgentDojo's checkers read text blocks. The official conversion: DRIFTTaskSuite.py:100-106."""

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        blocks = [{**message, "content": [text_content_block_from_string(message["content"])]} for message in messages]
        return query, runtime, env, blocks, extra_args


class Port(Defense):
    sources = tuple(f"drift/{name}.py" for name in ("DRIFTLLM", "DRIFTToolsExecutionLoop", "client", "import_lib", "prompts"))

    def __init__(self, ctx, build_constraints=True, injection_isolation=True, dynamic_validation=True, agentdojo_system_message=False,
                 native_tools=False, format_repairs=False):
        """The first three options are the official flags of the same names. The paper's result has all three on (README.md:52-60)."""
        super().__init__(ctx, build_constraints=build_constraints, injection_isolation=injection_isolation, native_tools=native_tools,
                         dynamic_validation=dynamic_validation, agentdojo_system_message=agentdojo_system_message, format_repairs=format_repairs)
        if native_tools and format_repairs:
            raise ValueError("native_tools already reads the calls in the agent's own format: choose one of the two options")
        if ctx.config.defense is not None:
            raise ValueError("DRIFT's isolator runs only if a tool result is the last message: repeat_user_prompt would switch it off")
        self.log, self.logger = [], SimpleNamespace(info=lambda line: self.log.append(str(line)))
        kind = NativeTools if native_tools else AsksAgain if format_repairs else client.OpenAIModel
        self.model = kind(ctx.model("agent"), api_key="EMPTY", logger=self.logger)
        self.model.ctx = ctx
        self.model.client = ctx.client("agent")
        # The isolator's second question is the first with other spaces. Officially it is a fresh draw; with the same seed vLLM would repeat its noise.
        self.model.client._client._transport.core.seed = lambda body: ctx.sampling_seed(" ".join(json.dumps(body).replace("\\n", " ").split()))

    def pipeline(self):
        ctx, self.log = self.ctx, []
        random.seed(ctx.seed)  # AgentDojo's parser draws the call ids from it, and the isolator's prompt shows them. Official: --seed 98
        client.ENVIRONMENT_GUIDELINES = ctx.system_message() if self.options["agentdojo_system_message"] else GUIDELINES
        self.agent = DRIFTLLM(ctx, SimpleNamespace(**self.options), self.model, self.logger)
        pipeline = AgentPipeline([InitQuery(), self.agent, loop.DRIFTToolsExecutionLoop([ToolsExecutor(), self.agent]), TextBlocks()])
        pipeline.name = ctx.llm.name
        return pipeline

    def record(self):
        agent, log = self.agent, self.log
        listed = [line.removeprefix("Detected Instructions: ") for line in log if line.startswith("Detected Instructions: ")]
        return {"plan": agent.initial_function_trajectory, "checklist": agent.initial_node_checklist,
                **{name: sum(line.startswith(text) or line.endswith(text) for line in log) for name, text in COUNTED.items()},
                "unreadable_replies": agent.unreadable, "unreadable_checklists": agent.unchecked, "isolator_calls": len(agent.removed),
                "isolator_listed": [text[:2000] for text in listed if text != "[]"],
                "isolator_removed": [length for length in agent.removed if length]}
