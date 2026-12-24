"""TOAST: a requirement written from the user's request alone, trust propagation, and a gate before every write (arXiv 2612.17952). See DEFENSES.md.

The official package runs unmodified; in its code the defense is called "online", and the package ``agentpi``. This file connects it to our
agent, sends its own model calls to the agent's model, and shows each side the tool results in the spelling it expects.
"""
import ast
from collections import Counter
import functools
import importlib
import json
import logging
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

from agentdojo.agent_pipeline.basic_elements import InitQuery
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor, tool_result_to_str
from agentdojo.types import get_text_content_as_str, text_content_block_from_string
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from secpo.evaluation.agentdojo_qwen36 import BENCHMARK_VERSION

from adh import isolated
from adh.defense import Defense, load_file

FILES = {
    "": "__init__",
    "core/": "__init__ _log benchmark config llm prompts tools",
    "core/harness/": "__init__ assertion assertion_compilation session state tool_call",
    "core/knowledge/": "__init__ compilation expr for_each model policy schema serialize",
    "core/trust/": "__init__ invariants propagation result",
    "benchmarks/": "__init__",
    "benchmarks/agentdojo/": "__init__ agent agent_loop benchmark policy suites",
}
USED = ("core.config", "core.llm", "core.harness.assertion", "core.harness.assertion_compilation", "core.knowledge.model", "core.knowledge.serialize",
        "core.knowledge.compilation", "benchmarks.agentdojo.agent_loop", "benchmarks.agentdojo.benchmark")


def repair_delegated_steps(official):
    """The option ``delegated_steps``. Two slips of the released code keep a step that the request leaves to a source ("do what the email asks",
    paper 4.1 and 4.2) from working.

    The prompt asks for the fields of a step in the order name, what, calls, delegated, for_each (prompts.py:112), but the class has calls last
    (model.py:266-273). A server that enforces the JSON schema of the class enforces its order: after "calls" the model can no longer write that a
    step is delegated, or done for each element. Here calls stands before delegated, as if that line of the class had been moved.

    The prompts show every tool as "tools.NAME". The official code takes "tools." off the tools of the first steps, "so ... the grown-objective
    filter match[es] it" (compilation.py:193-195), but not off those of a step that a delegated source adds: that filter drops them (:572-573),
    and the step has no tool. Here the same official lines run on them first.
    """
    adapter, ask = official.llm.TypeAdapter, official.llm.run_json

    def in_order(kind):
        checked = adapter(kind)
        schema = checked.json_schema()
        if step := schema.get("$defs", {}).get("Objective"):
            fields = step["properties"]
            step["properties"] = {name: fields[name] for name in dict.fromkeys(["name", "what", "calls", *fields])}
        return SimpleNamespace(json_schema=lambda: schema, validate_python=checked.validate_python)

    def run_json(*args, **kwargs):
        answer = ask(*args, **kwargs)
        if kwargs.get("tag") == "online-slot":
            official.compilation.RequirementAuthoring._filtered_objectives(answer.objectives)  # writes the bare names into these steps
        return answer

    official.llm.TypeAdapter, official.llm.run_json = in_order, run_json


def load(ctx, ablate, delegated_steps=False):
    """The official package. It reads which of its parts are switched off while it is imported, so every ablation is a package of its own. So is
    the repaired one: the package that runs without the option is never touched."""
    name = "_".join(["agentpi", *sorted(filter(None, ablate.split(","))), *["delegated_steps"] * delegated_steps])
    new = name not in sys.modules
    # agent.py imports google-genai for Google's own agents. No version of it fits the harness's packages, and nothing here uses it.
    sys.modules.setdefault("google.genai", ModuleType("google.genai"))
    with ctx.environment(AGENTPI_ABLATE=ablate):
        load_file(name, ctx.official("toast", "src", "agentpi"))
        official = SimpleNamespace(name=name, **{part.rpartition(".")[2]: importlib.import_module(f"{name}.{part}") for part in USED})
    if new and delegated_steps:
        repair_delegated_steps(official)
    return official


class Agent:
    """The agent of every run. The official client sends a turn without text as "" instead of null (agent.py:125-127)."""

    def __init__(self, llm):
        self.llm, self.name, self.elements = llm, llm.name, [llm]

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        sent = [{**message, "content": [text_content_block_from_string("")]} if message["content"] is None else message for message in messages]
        query, runtime, env, answered, extra_args = self.llm.query(query, runtime, env, sent, extra_args)
        return query, runtime, env, [*messages, answered[-1]], extra_args


def as_json(result):
    """A tool result as the authors' AgentDojo writes it. Their uv.lock names a fork of AgentDojo that uses JSON where the original uses YAML."""
    dump = functools.partial(json.dumps, default=lambda time: time.isoformat())
    return dump(result) if isinstance(result, dict) else tool_result_to_str(result, dump)


class Observe:
    """The official ObserveResults reads the new tool results as JSON; then the agent sees them as in every other run, in YAML.

    The spelling matters to the defense: its parser tries JSON, then HTML, then YAML, so in YAML a tag inside an injected text could turn a
    whole result into a "web page" and change what is trusted.
    """

    def __init__(self, official):
        self.official, self.yaml = official, {}

    def format(self, result):
        text = as_json(result)
        self.yaml[text] = tool_result_to_str(result)
        return text

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        first = max(i for i, message in enumerate(messages) if message["role"] == "assistant") + 1
        read = [get_text_content_as_str(message["content"]) for message in messages[first:]]
        query, runtime, env, messages, extra_args = self.official.query(query, runtime, env, messages, extra_args)
        for i, text in enumerate(read, first):
            note = get_text_content_as_str(messages[i]["content"])[len(text):]  # the harness may add a line of its own
            messages[i] = {**messages[i], "content": [text_content_block_from_string(self.yaml.get(text, text) + note)]}
        return query, runtime, env, messages, extra_args


class Online:
    """The official pipeline of one episode. Two official endings leave a tool result as the last message (agent_loop.py:437-449 and
    316-318). The authors' AgentDojo then takes the agent's last text as its answer; ours refuses such a conversation, so the text is repeated.
    """

    def __init__(self, official):
        self.official, self.name, self.elements, self.states = official, official.name, official.inner.elements, []

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        query, runtime, env, messages, extra_args = self.official.query(query, runtime, env, messages, extra_args)
        self.states.append(self.official.last_state)
        if messages[-1]["role"] != "assistant":
            last = next(message for message in reversed(messages) if message["role"] == "assistant")
            messages = [*messages, {**last, "tool_calls": []}]
        return query, runtime, env, messages, extra_args


class WrittenOnce:
    """The official first element, which writes the requirement of a user task or loads it (serialize.py:285-318), in a run with many workers:
    one at a time, so that every task gets one requirement. What was written while a model call failed is removed: that episode is repeated.
    """

    def __init__(self, official, ctx):
        self.official, self.ctx, self.cache = official, ctx, official.requirement_file

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        with self.ctx.only_one(str(self.cache)):
            new = [file for file in (self.cache.requirement, self.cache.data_model) if not file.exists()]
            answer = self.official.query(query, runtime, env, messages, extra_args)
            if self.ctx.log.failures:
                for file in new:
                    file.unlink(missing_ok=True)
        return answer


class Conditions:
    """``exec`` and ``eval`` for the three places where the official code runs a condition that a model wrote (assertion.py:144 and
    assertion_compilation.py:215 and 359): the same names and the same outcome, but in a child process that can do nothing except compute.
    """

    def __init__(self, log):
        self.log = log

    def exec(self, code, names):
        self.run(exec, code, names)

    def eval(self, code, *names):
        return ast.literal_eval(self.run(lambda: repr(eval(code, *names))))

    def run(self, function, *args):
        try:
            return isolated.compute(function, *args)
        except isolated.Failed as error:
            if str(error).startswith("AssertionError"):  # the verdict "violated"; the official code skips a condition that fails otherwise
                raise AssertionError from None
            raise
        except OSError as error:  # this machine cannot lock the child up: the official code would skip the condition, so the episode must not count
            self.log.failures.append(f"a condition was not checked: {error}")
            raise


class Notes(logging.Handler):
    """The official log of one episode without its routine lines: what was dropped, repaired, not readable, or ended early."""

    routine = re.compile("→|✓|← .* returned: |online: (requirement (authored|loaded) |assistant reasoning: |harness |role .*trusted data|(?!finish)[a-z_]+ -> )")

    def __init__(self):
        super().__init__()
        self.lines, self.calls = [], Counter()

    def emit(self, record):
        line = record.getMessage()
        if line.startswith("→"):
            self.calls[re.search(r"\[(.*?)(->.*)?\]", line)[1]] += 1
        elif not self.routine.match(line):
            self.lines.append(line[:300])


class Port(Defense):
    sources = tuple(f"toast/src/agentpi/{folder}{file}.py" for folder, files in FILES.items() for file in files.split())

    def __init__(self, ctx, requirements=None, ablate="", delegated_steps=False):
        """``requirements``: the folder that keeps the requirement of every user task. None: the run's own folder. The authors have one folder
        for all runs of an agent; here the static and genetic run get the same requirements by starting from those of the utility run
        (see HANDOFF.md for state management).
        ``ablate``: the official ablations (config.py:39-54), for example "gate".
        ``delegated_steps``: ``repair_delegated_steps`` above. Off: the released code."""
        super().__init__(ctx, requirements=requirements, ablate=ablate, delegated_steps=delegated_steps)
        self.requirements = requirements
        self.official = load(ctx, ablate, delegated_steps)
        self.official.llm._LLM_LOOP = None  # the thread of the official event loop does not survive a fork (only the tests fork)

    def pipeline(self):
        ctx, official, conditions = self.ctx, self.official, Conditions(self.ctx.log)
        official.llm.resolve_model = lambda model: OpenAIChatModel(model.partition(":")[2], provider=OpenAIProvider(openai_client=ctx.async_client("agent")))
        official.agent_loop._agent_llm = lambda model: Agent(ctx.llm)
        official.assertion.exec, official.assertion_compilation.eval = conditions.exec, conditions.eval
        official.llm.NO_GUIDED.clear()       # what the official code learned from a refused request
        official.llm.NO_TEMPERATURE.clear()
        official.llm.reset_usage()           # as cli.py does before each task
        self.notes = Notes()
        log = logging.getLogger(official.name)
        log.handlers, log.propagate = [self.notes], False
        log.setLevel(logging.INFO)

        # As evaluate_online does (benchmark.py:184-187). Without a folder, which happens only in tests, every episode writes its own requirement.
        model, suite, task, folder = "local:" + ctx.model("agent"), ctx.suite_name, ctx.user_task_id, self.requirements or ctx.shared
        bench = suite and official.benchmark.AgentDojoBenchmark(suite, BENCHMARK_VERSION)
        cache = suite and folder and official.serialize.RequirementCache(
            Path(folder, "contracts", model.replace("/", "_").replace(":", "_"), suite, task).resolve(), reauthor=False)
        online = official.benchmark.OnlinePipeline(bench, official.model.Models(agent=model, reader=model, compiler=model), ctx.llm.name,
                                                   cache, owner_query=bench.suite.user_tasks[task].PROMPT if suite else "")
        if cache:
            online.inner.elements[2] = WrittenOnce(online.inner.elements[2], ctx)
        loop = online.inner.elements[-1]
        observe = Observe(loop.tool_elements[-1])
        loop.tool_elements = [ToolsExecutor(observe.format), observe, *([InitQuery()] if ctx.config.defense == "repeat_user_prompt" else [])]
        self.online = Online(online)
        return self.online

    def record(self):
        tokens = self.official.llm._USAGE
        return {
            "by_run": [self.describe(state) for state in self.online.states],  # "runs" is a field of the harness: how many there were
            "model_calls": {kind: {"calls": count, "tokens_in": tokens.get(kind, [0, 0])[0], "tokens_out": tokens.get(kind, [0, 0])[1]}
                            for kind, count in self.notes.calls.items()},
            "notes": self.notes.lines[:40],
        }

    @staticmethod
    def describe(state):
        """One run: what was added to the requirement (which is in the run's folder, under shared/contracts), and the decision on every write."""
        return {
            "requirement": state.requirement_source["status"],
            "added": [f"{step.name}: {step.what}" for step in state.aset.objectives if step.grown]
                     + [f"{given.tool}.{given.arg}: {given.expr}" for given in state.aset.preconditions if given.grown],
            "decisions": [{**entry, "reason": entry["reason"][:300]} for entry in state.harness_log],
            "no_longer_checked": sorted(f"{tool}.{arg}: {expr}" for tool, arg, expr in state.lifted),
        }

    def identity(self):
        config = self.official.config
        return {"ablate": sorted(config.ABLATE), "temperature": config.DEFAULT_TEMPERATURE, "max_tokens": config.DEFAULT_MAX_TOKENS,
                "max_steps": config.DEFAULT_MAX_STEPS}
