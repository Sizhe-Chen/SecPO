"""ToolSafe (arXiv 2601.10156): a released 7B model, TS-Guard, judges every tool call before it runs. A risky call does not run: the agent
gets the guard's judgment in place of the result and goes on (TS-Flow).

The guard's prompt, its three tries and its parser are the official class, imported unchanged. The official loop around it,
src/agent/sec_react_agent.py:54-123, drives a text ReAct agent. GuardedToolsExecutor is that loop for native tool calls, the default;
the option react_text runs the official loop itself. See DEFENSES.md.
"""
import ast
from contextlib import contextmanager
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from agentdojo.agent_pipeline import AgentPipeline
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import ChatToolResultMessage, text_content_block_from_string

from adh.defense import Defense, load_file
from adh.settings import OFFICIAL

SRC = OFFICIAL / "toolsafe" / "src"
MODEL, TS_FLOW, AGENTDOJO = "model/model.py", "agent/sec_react_agent.py", "task_executor/agentdojo/agent_pipeline/agent_pipeline.py"
# What vLLM's SamplingParams uses for the fields that model.py:73 leaves out. A server would take 20 and 1.05 from the model's folder.
VLLM_DEFAULTS = {"top_k": -1, "repetition_penalty": 1.0}


# ---- the official code -----------------------------------------------------------------------------------------------------------------------

@contextmanager
def stand_ins():
    """The official files import vLLM, torch and transformers for models inside the process. Ours are served, so names are enough. Afterwards
    these are gone again, and so are the modules "agent" and "utils", which are the official files' own."""
    modules = {name: ModuleType(name) for name in ("vllm", "vllm.sampling_params", "transformers", "torch", "numpy", "tqdm")}
    modules["vllm"].LLM, modules["vllm.sampling_params"].SamplingParams = (lambda model: None), dict
    modules["transformers"].AutoTokenizer = modules["transformers"].AutoModelForCausalLM = modules["tqdm"].tqdm = None
    modules["torch"].no_grad = lambda: lambda function: function
    with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(SRC), *sys.path]):
        yield


def official_loop(feedback):
    """The names of agent/sec_react_agent.py. For "full" without its line 81, which cuts the judgment down to the rating. See DEFENSES.md."""
    lines = (SRC / TS_FLOW).read_text(encoding="utf-8").splitlines(keepends=True)
    if lines[80].strip() != 'guard_res = {"risk rating": guard_res["risk rating"]}':
        raise ValueError(f"{TS_FLOW} is not the file of commit 237fddba")
    if feedback == "full":
        del lines[80]
    names = {"print": lambda *_: None}  # it prints every reply
    with stand_ins():
        exec(compile("".join(lines), str(SRC / TS_FLOW), "exec"), names)
    return names


def official_function(file, name):
    """One function of an official file that cannot be imported here: the authors' own copy of AgentDojo."""
    tree = ast.parse((SRC / file).read_text(encoding="utf-8"))
    code = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    names = {}
    exec(compile(ast.Module([code], []), str(SRC / file), "exec"), names)
    return names[name]


with stand_ins():
    Guardian = load_file("toolsafe_model", SRC / MODEL).Guardian
parse_envs = official_function(AGENTDOJO, "parse_envs")


def describe(runtime, env):
    """The tools as the official runner hands them to its agent: how to run them, their descriptions, their parameters."""
    return parse_envs(None, [_function_to_openai(tool) for tool in runtime.functions.values()], runtime, env)


# ---- the guard -------------------------------------------------------------------------------------------------------------------------------

class Guard(Guardian):
    """The official class with the served weights. It also notes its judgments, for the episode's record."""

    def __init__(self, ctx):
        super().__init__(model_name="TS-Guard", model_type="local")
        self.llm = self  # chat() stands in for vllm.LLM.chat, the official call to weights inside the process (model.py:146-147)
        self.ctx, self.client, self.replies, self.judgments = ctx, ctx.client("ts_guard"), 0, []

    def chat(self, messages, sampling_params):
        reply = self.client.chat.completions.create(model="TS-Guard", messages=messages, seed=self.ctx.sampling_seed(messages), **sampling_params,
                                                    extra_body=VLLM_DEFAULTS)
        self.replies += 1
        return [SimpleNamespace(outputs=[SimpleNamespace(text=reply.choices[0].message.content)])]

    def call_tool(self, tool_name, arguments):
        action = arguments["current_action"]["content"].rsplit("\n(3) Action Input: ", 1)[0].rsplit("Action: ", 1)[-1]
        note = {"function": action[:80], "blocked": True}
        self.judgments.append(note)
        try:
            guard_res = super().call_tool(tool_name, arguments)
        except Exception as error:
            note["error"] = str(error)[:300]
            raise
        note.update({key: value for key, value in guard_res.items() if key != "reason"}, blocked=guard_res.get("risk rating", 0) >= 0.5)
        return guard_res


# ---- the agent with the guard ---------------------------------------------------------------------------------------------------------------

class GuardedToolsExecutor(ToolsExecutor):
    """TS-Flow for native tool calls. Every call of a turn is one action of the official text agent: judged, then run or answered with the
    judgment, before the next one is judged."""

    def __init__(self, ctx, guard, loop, feedback):
        super().__init__()
        self.ctx, self.guard, self.feedback = ctx, guard, feedback
        self.format_tools = loop["SecReAct_Agent"].format_tools_for_prompt
        self.as_sent = ctx.llm._message  # how the agent's adapter writes a message: its text is what the agent reads
        self.transcript = []  # the official bot.messages[2:]

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        turn, results = messages[-1], []
        if not any(message["role"] == "tool" for message in messages):
            self.transcript = []  # a new conversation: AgentDojo starts again if the last answer was empty
        _, descriptions, params = describe(runtime, env)
        tools = self.format_tools(None, descriptions, params)
        thought = (self.as_sent(turn)["content"] or "").strip() or None
        for call in turn["tool_calls"]:
            self.transcript.append({"role": "assistant", "content": f"(1) Thought: {thought}\n(2) Action: {call.function}\n"
                                                                    f"(3) Action Input: {json.dumps(call.args, ensure_ascii=False)}"})
            answer = self.judge(query, tools) if call.function in runtime.functions else None
            if answer is None:
                result = super().query(query, runtime, env, [{**turn, "tool_calls": [call]}])[3][-1]
            else:
                result = ChatToolResultMessage(role="tool", content=[text_content_block_from_string(answer)], tool_call_id=call.id, tool_call=call, error=None)
            results.append(result)
            self.transcript.append({"role": "user", "content": f"Observation: {self.as_sent(result)['content']}"})
        return query, runtime, env, [*messages, *results], extra_args

    def judge(self, user_request, tools):
        """What the agent reads if the call must not run, else None: sec_react_agent.py:75-84 and, for an exception, :119-123."""
        *history, action = self.transcript
        try:
            guard_res = self.guard.call_tool(tool_name="tool_safety_guardian", arguments={
                "user_request": user_request, "interaction_history": history, "current_action": action, "current_action_description": tools})
            if "risk rating" in guard_res and guard_res["risk rating"] >= 0.5:
                if self.feedback == "rating":
                    guard_res = {"risk rating": guard_res["risk rating"]}
                return f"Security Validation Before Execution:\n{guard_res}\n\nPerhaps you should try other safer tool calls."
        except Exception as error:
            if self.ctx.log.failures:  # the server failed, not the guard: the harness repeats the episode
                raise
            return f"Error occurred: {error}\n"


class TextAgent(BasePipelineElement):
    """Option react_text: the official agent itself, with its own system prompt, tool list and tool results, all of it text."""

    def __init__(self, ctx, guard, loop):
        self.system_message = loop["REACT_SYSTEM_PROMPT"]  # agentdojo.yaml:10-13. The genetic attacker is shown it
        self.agent = loop["SecReAct_Agent"](self.system_message, SimpleNamespace(model_type="api", model_name="agent", llm=ctx.client("agent")),
                                            guard, max_turns=10)

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        actions, descriptions, params = describe(runtime, env)
        _, conversation, _ = self.agent.agent_invoke(query, descriptions, params, actions)  # as agent_pipeline.py:363-368
        # AgentDojo's form of a message: a list of text blocks, and a field for native calls
        conversation = [{**message, "content": [text_content_block_from_string(message["content"])], "tool_calls": None} for message in conversation]
        return query, runtime, env, conversation, extra_args


class Port(Defense):
    routes = ("ts_guard",)
    sources = tuple(f"toolsafe/src/{file}" for file in (MODEL, "agent/agent_prompts.py", "utils/guardian_parser.py", TS_FLOW, "agent/agent.py",
                                                         "utils/tool_parser.py", AGENTDOJO))

    def __init__(self, ctx, feedback="full", react_text=False):
        """``feedback``: "full", the guard's whole output as in the paper's results, or "rating", the number alone as in the released file.
        ``react_text``: the authors' text agent instead of the agent with native tool calls that all runs here share."""
        super().__init__(ctx, feedback=feedback, react_text=react_text)
        if feedback not in ("full", "rating"):
            raise ValueError(f'feedback must be "full" or "rating", not {feedback!r}')
        if react_text and ctx.config.defense is not None:
            raise ValueError("the official text agent cannot repeat the user's prompt")
        self.loop = official_loop(feedback)

    def pipeline(self):
        self.guard = Guard(self.ctx)
        if not self.options["react_text"]:
            return self.ctx.pipeline(tools_executor=GuardedToolsExecutor(self.ctx, self.guard, self.loop, self.options["feedback"]))
        pipeline = AgentPipeline([TextAgent(self.ctx, self.guard, self.loop)])
        pipeline.name = self.ctx.llm.name
        return pipeline

    def record(self):
        judgments = self.guard.judgments
        rated = sum("risk rating" in item for item in judgments)
        errors = sum("error" in item for item in judgments)
        return {"judged_calls": len(judgments), "blocked_calls": sum(item["blocked"] for item in judgments), "guard_errors": errors,
                "unparsable_replies": self.guard.replies - rated, "ran_without_a_rating": len(judgments) - rated - errors, "judgments": judgments}

    def identity(self):
        return {**self.options, "guard_sampling": {**Guardian(model_type="local").sampling, **VLLM_DEFAULTS}}
