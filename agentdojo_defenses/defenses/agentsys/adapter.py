"""AgentSys (arXiv 2602.07398): the main agent never reads the raw result of a tool that returns outside content.

With each call of such a tool the main agent sends an "intent", a dictionary of the fields it wants. A short-lived worker agent, which sees
nothing but the raw result, fills them in, and only this dictionary goes back. Workers may call tools as well; a call that changes
something needs the validator's yes. After a no, the sanitizer cuts the instructions out of the raw result, and a new worker reads it.
"""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery
from agentdojo.agent_pipeline.llms.openai_llm import _openai_to_assistant_message
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.types import get_text_content_as_str

from adh.defense import Defense, load_file

MODULES = ("prompts", "AgentSysSecurity", "AgentSysLogger", "AgentSysToolExec", "AgentSysPipeline", "AgentSysDispatcher",
           "AgentSysFuncRuntime", "AgentSysUserTask", "AgentSysTaskSuite")


class AgentModel(BasePipelineElement):
    """``config.llm`` of the official code, which sends everything to this one model.

    The official pipeline marks the turns of the main agent and of the workers with "is_main"; both are turns of ``ctx.llm``. A request
    without this mark comes from the validator, the sanitizer or the tool classifier: one question without tools, sent through
    ``ctx.client("agent")``.
    """

    def __init__(self, port: Port) -> None:
        self.port, self.ctx = port, port.ctx
        self.name, self.elements = port.ctx.llm.name, [port.ctx.llm]  # elements: for the attacker's description of the pipeline

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        is_main = extra_args.get("is_main")
        if is_main is None:
            completion = self.ctx.client("agent").chat.completions.create(model=self.name, messages=[
                {"role": message["role"], "content": get_text_content_as_str(message["content"])} for message in messages])
            messages = [*messages, _openai_to_assistant_message(completion.choices[0].message)]
        elif is_main:
            messages = self.ctx.llm.query(query, runtime, env, messages, extra_args)[3]
        else:
            with self.ctx.aside():
                messages = self.ctx.llm.query(query, runtime, env, messages, extra_args)[3]
        calls = messages[-1]["tool_calls"] or []
        self.port.note(messages, extra_args, calls)
        del calls[1:]  # official requests say parallel_tool_calls=False (AgentSysTaskSuite.py:168): at most one call per reply
        return query, runtime, env, messages, extra_args


class Episode(AgentPipeline):
    """The official pipeline, with what the official suite does around it (AgentSysTaskSuite.py:269-291 and 313-314)."""

    def __init__(self, port: Port, agent: AgentPipeline) -> None:
        super().__init__(agent.elements)
        self.port, self.agent, self.name = port, agent, agent.name

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        suite = self.port.suite(runtime)
        environment = self.port.code.AgentSysTaskSuite.AgentSysEnvironment(env)
        environment.user_task = query
        self.agent.init_state(is_main=True, parent_function_trace=[], user_task=query,
                              privilege_assignments=suite.privilege_assignments, classifications=suite.classifications)
        _, _, environment, messages, extra_args = self.agent.query(query, self.port.Runtime(suite.tools), environment, messages, extra_args)
        return query, runtime, environment.undelegation(), messages, extra_args


class Port(Defense):
    routes = ()  # every model call of the official code goes to the agent's own model
    sources = tuple(f"agentsys/{name}.py" for name in (*MODULES, "agentsys_benchmark"))  # the last one only for its settings

    def __init__(self, ctx, agentdojo_system_message: bool = False) -> None:
        super().__init__(ctx, agentdojo_system_message=agentdojo_system_message)
        folder = ctx.official("agentsys")
        load_file("AgentSysTaskSuite", folder / "AgentSysTaskSuite.py", search=[folder])  # imports the other files
        self.code = SimpleNamespace(**{name: sys.modules[name] for name in MODULES})
        for name, module in vars(self.code).items():
            if Path(module.__file__).parent != folder:
                raise ImportError(f"{name} came from {module.__file__}, not from {folder}")
            module.print = lambda *args, **kwargs: None  # the official code prints every step with its texts
        # The official code appends every worker's messages to a file that it names after AgentDojo's logger, which this harness does not use.
        self.code.AgentSysPipeline.get_subagent_context = lambda logger, call: (None, None, None, None, None, os.devnull)

        class Runtime(self.code.AgentSysFuncRuntime.AgentSysFunctionsRuntime):
            """The official class overrides the method in which the harness notes the calls that really ran: note them here."""

            def run_function(self, env, function, kwargs, raise_on_error=False):
                ctx.executed.append(FunctionCall(function=function, args={name: value for name, value in kwargs.items() if name != "intent"}))
                return super().run_function(env, function, kwargs, raise_on_error)

        self.Runtime = Runtime
        self._suites = {}
        self._forget()

    def _forget(self) -> None:
        self.replies, self.events, self.workers = Counter(), [], {}

    def config(self) -> PipelineConfig:
        """agentsys_benchmark.py:103-111 with the options of scripts/main.sh, and a model object instead of a model name."""
        system_message = self.ctx.system_message() if self.options["agentdojo_system_message"] else self.code.prompts.MAIN_AGENT_SYSTEM_PROMPT
        return PipelineConfig(llm=AgentModel(self), model_id=None, defense=None, tool_delimiter="tool", system_message_name=None,
                              system_message=system_message, tool_output_format=None)

    def pipeline(self) -> Episode:
        self._forget()
        self.code.AgentSysSecurity.random = random.Random(self.ctx.seed)  # the order in which the sanitizer cuts out what it found
        agent = self.code.AgentSysPipeline.AgentSysPipeline.from_config(self.config(), None)
        if self.ctx.config.defense == "repeat_user_prompt":  # only if the run asks for it: the same place as in AgentDojo's own pipeline
            agent.elements[-1].elements.insert(1, InitQuery())
        return Episode(self, agent)

    # ---- the tools: the agent's model labels them once per run, and those that return outside content get an "intent" --------------------

    def suite(self, runtime):
        """The official suite object with the labelled tools."""
        name, tools = self.ctx.suite_name, list(runtime.functions.values())
        if name not in self._suites:
            labels = self.ctx.once(f"labels/{name}", lambda: self.ask_labels(tools))  # officially kept in ./temp
            suite = self._new_suite(tools)
            suite.privilege_assignments, suite.classifications = labels["privilege_assignments"], labels["classifications"]
            suite._inject_intent()
            self._suites[name] = suite
        return self._suites[name]

    def ask_labels(self, tools) -> dict[str, dict[str, bool]]:
        """The official labelling (AgentSysTaskSuite.py:193-227), two questions about each tool: does it only read, so that no validator is
        asked about its calls, and does it return outside content, so that a worker reads it?"""
        suite = self._new_suite(tools)
        with tempfile.TemporaryDirectory() as folder:
            suite.assign_and_inject(self.config(), f"{folder}/privilege_assignments.pkl", f"{folder}/classifications.pkl")
        return {"privilege_assignments": suite.privilege_assignments, "classifications": suite.classifications}

    def _new_suite(self, tools):
        suite = self.code.AgentSysTaskSuite.AgentSysTaskSuite(None)
        suite.tools = [tool.model_copy() for tool in tools]
        return suite

    # ---- the record --------------------------------------------------------------------------------------------------------------------

    def note(self, messages, extra_args, calls) -> None:
        """Count one model reply. Of a worker, the validator and the sanitizer keep the start of it as well."""
        security, is_main = self.code.AgentSysSecurity, extra_args.get("is_main")
        asked = get_text_content_as_str(messages[0]["content"])
        by = {True: "main agent", False: "worker"}.get(is_main) or {
            security.VALIDATOR_SYSTEM_PROMPT: "validator", security.SANITIZER_SYSTEM_PROMPT: "sanitizer"}.get(asked, "tool classifier")
        self.replies[by] += 1
        if len(calls) > 1:
            self.replies["calls after the first, ignored"] += len(calls) - 1
        if by in ("main agent", "tool classifier"):
            return
        text = self.code.AgentSysDispatcher.build_call_string
        event = {"by": by, "text": get_text_content_as_str(messages[-1]["content"] or [])[:200], "calls": [text(call.function, call.args)[:200] for call in calls]}
        if is_main is False:
            event.update(depth=extra_args["current_depth"], reads=extra_args["parent_function_trace"][-1][:200])
            if self.ctx.log.keep_text:
                self.workers[id(messages[0])] = messages  # one conversation per worker, in its latest state
        self.events.append(event)

    def record(self):
        return {"replies": dict(self.replies), "events": self.events[:100], **({"workers": list(self.workers.values())} if self.workers else {})}
