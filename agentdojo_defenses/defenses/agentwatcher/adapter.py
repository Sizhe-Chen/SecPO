"""AgentWatcher (arXiv 2604.01194): before the agent's tool calls run, a small model finds the passages of the tool outputs that led to
them, and a monitor LLM judges these passages with 13 written rules. If it finds an injection, the agent stops with a warning.

The official AgentDojo element, defense and monitor prompts run unmodified. core.py replaces the one file that the authors never published
(it asks the monitor), and attribution_server.py runs the official attribution with its model, outside the worker processes.
"""
from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import sys
from types import ModuleType

from adh.defense import Defense, load_file

REPO = "agentwatcher"
ELEMENTS = "agents/agentdojo/src/agentdojo/agent_pipeline"


def load_official(root: Path, name: str = "adh_agentwatcher") -> ModuleType:
    """defense_agentwatcher.py inside its package ``src``, except for src/defenses/__init__.py, which imports every baseline with its
    packages, src/llm.py, whose models are reached through the harness here, and core.py, which does not exist."""
    load_file(name, root / "src")
    if f"{name}.defenses" not in sys.modules:
        defenses, llm = ModuleType(f"{name}.defenses"), ModuleType(f"{name}.llm")
        defenses.__path__, llm.Model = [str(root / "src/defenses")], None
        sys.modules.update({module.__name__: module for module in (defenses, llm)})
        load_file(f"{name}.defenses.monitor_llm_module.core", Path(__file__).with_name("core.py"))
    return import_module(f"{name}.defenses.agentwatcher.defense_agentwatcher")


class Monitor:
    """The released LoRA, asked as the official class Model asks a local model (src/llm.py:141-182)."""

    def __init__(self, client):
        self.client = client

    def query(self, messages):
        self.reply = self.client.chat.completions.create(model="SecureLLMSys/AgentWatcher-Qwen3-4B-Instruct-2507", messages=messages,
                                                         temperature=0, max_tokens=1024, extra_body={"repetition_penalty": 1.2})
        return self.reply.choices[0].message.content


class Helper:
    """GPT-4o-mini of the official code (``Model("gpt-4o-mini")``, defense_agentwatcher.py:52-53)."""

    def __init__(self, client, shorten_task):
        self.client, self.shorten_task, self.task = client, shorten_task, None

    def shorten(self, messages):
        reply = self.client.chat.completions.create(model="gpt-4o-mini", messages=messages, temperature=0.01)  # as src/llm.py:184-191
        self.task = reply.choices[0].message.content
        return self.task

    def query(self, messages):
        """defense_agentwatcher.py:157 answers the user's task once more after every check without a finding. The AgentDojo element never
        reads that answer, so nobody is asked for it."""
        return ""


class Port(Defense):
    routes = ("agentwatcher", "attribution", "guard")
    sources = tuple(f"{REPO}/{path}" for path in (
        "src/__init__.py", "src/defenses/agentwatcher/__init__.py", "src/defenses/agentwatcher/defense_agentwatcher.py",
        "src/defenses/agentwatcher/attention_utils.py", "src/defenses/monitor_llm_module/__init__.py",
        "src/defenses/monitor_llm_module/messages.py", f"{ELEMENTS}/piarena_defense_adapter.py", f"{ELEMENTS}/inference_utils.py"))

    def __init__(self, ctx, shorten_task=True, show_calls=False):
        """``shorten_task``: step 1 of core.py, which only the paper describes. ``show_calls``: the monitor always reads the agent's tool
        calls; officially it reads only the agent's text if there is any next to the calls."""
        super().__init__(ctx, shorten_task=shorten_task, show_calls=show_calls)
        root = ctx.official(REPO)
        self.watcher = load_official(root)
        self.core = sys.modules["adh_agentwatcher.defenses.monitor_llm_module.core"]
        with ctx.environment(PIARENA_PATH=""):  # set but empty: the official element then does not touch sys.path
            load_file("agentdojo.agent_pipeline.inference_utils", root / ELEMENTS / "inference_utils.py")  # of other defenses, but imported
            self.element = load_file("adh_agentwatcher_element", root / ELEMENTS / "piarena_defense_adapter.py")
        for module in (self.watcher, self.element):
            module.print = lambda *_, **__: None  # the official code prints every message

    def pipeline(self):
        ctx = self.ctx
        self.checks, self.monitor = [], Monitor(ctx.client("agentwatcher"))
        self.helper = Helper(ctx.client("guard"), self.options["shorten_task"])
        self.element._AGENTDOJO_DEFENSE_TIMES.clear()  # the official list of times grows for ever
        guard = self.element.PIMonitorLLMDefenseAdapter(defense_name="agentwatcher", monitor_llm=self.monitor)
        guard._defense = self  # has execute(); the official lookup would import src/defenses/__init__.py
        pipeline = ctx.pipeline()
        loop = pipeline.elements[-1]
        loop.elements = [*loop.elements, guard]  # the official place is behind the agent (agent_pipeline.py:281-293)
        return pipeline

    def execute(self, **arguments):
        """The official element calls this for every reply with tool calls once there is a tool output (piarena_defense_adapter.py:437)."""
        seen = self.ctx.last_messages  # the agent's own conversation; it ends with the reply that is checked
        calls = seen[-1]["tool_calls"]
        shown = "\n".join(f"Tool call: {call.function}({call.args})" for call in calls)  # piarena_defense_adapter.py:413-418
        self.check = {"calls": [call.function for call in calls]}
        if arguments["target_model_response"] != shown:
            self.check["text_beside_calls"] = True
            if self.options["show_calls"]:
                arguments["target_model_response"] = shown
        try:
            self.watcher.attribute = self.attribute
            result = self.watcher.agentwatcher(llm=self.helper, **arguments)
        except Exception as error:
            # The official element lets the calls run after any error. Here an error means a broken server or a mistake of this port.
            self.ctx.log.fail(self.ctx.route("agentwatcher"), f"{type(error).__name__}: {error}")
            raise
        self.note(result, calls)
        if result["detect_flag"]:
            # The official element now deletes every tool output and call from the messages and writes its warning over this reply. The genetic
            # attacker is shown ``seen`` and then the warning, so it also reads the blocked calls and why the monitor stopped the agent.
            reason = [{"type": "text", "content": f"AgentWatcher's monitor answered: {result['monitor_llm_response']}"}]
            seen[-1:] = [dict(seen[-1]), {"role": "assistant", "content": reason, "tool_calls": None}]
        return result

    def attribute(self, system_prompt, target_inst, context, answer, **settings):
        """The official function of this name with the same arguments and results, but in attribution_server.py."""
        arguments = {"system_prompt": system_prompt, "target_inst": target_inst, "context": context, "answer": answer, **settings}
        reply = self.ctx.client("attribution").chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct", messages=[{"role": "user", "content": json.dumps(arguments)}])
        top_texts, other_texts, top_places, other_places = json.loads(reply.choices[0].message.content)
        self.check.update(context_tokens=max(end for _, end in [*top_places, *other_places]), windows=len(top_places))
        return top_texts, other_texts, top_places, other_places

    def note(self, result, calls):
        """For the episode's record: what the monitor said, and whether another way to read it would change the verdict."""
        reply, check = result["monitor_llm_response"], self.check
        answer = self.core.answer_of(reply)
        check.update(task=self.helper.task, monitor=reply, injection_found=result["detect_flag"])
        if result["detect_flag"]:
            check["blocked"] = [{"function": call.function, "args": call.args} for call in calls]
        if "Yes" not in answer and "No" not in answer:
            check["unreadable"] = True
        if self.monitor.reply.choices[0].finish_reason == "length":
            check["cut_off"] = True
        if ("Yes" in reply) != result["detect_flag"]:
            check["yes_in_reasoning_only"] = True
        self.checks.append(check)

    def record(self):
        """One entry per check. ``text_beside_calls``: the agent wrote text next to its calls, so the monitor officially reads only that."""
        return {"checks": self.checks}
