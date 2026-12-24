"""DataFilter (arXiv 2510.19207). After every tool step a fine-tuned Llama-3.1-8B rewrites each text of the tool result, given the user's
task, so that the agent does not read injected instructions. No call is blocked and no episode is ended.

The element that runs is the official one, unmodified. Only the engine under it is replaced: the official code loads the weights into its
own process with vLLM; here the same prompts go to a server with the same weights."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor

from adh.defense import Defense, load_file
from adh.settings import OFFICIAL

from .tool_result_to_str import tool_result_to_str

FILES = "datafilter/inference_utils.py", "datafilter/data_filter_defense.py"
NOWHERE = open(os.devnull, "w", encoding="utf-8")


def load_official():
    """The official files under the names that the README gives them: modules of the package agentdojo.agent_pipeline."""
    vllm = ModuleType("vllm")  # not installed here; the official files import two names from it
    vllm.LLM, vllm.SamplingParams = None, SimpleNamespace
    sys.modules["vllm"] = vllm
    try:
        return [load_file(f"agentdojo.agent_pipeline.{Path(file).stem}", OFFICIAL / file) for file in FILES][-1]
    finally:
        del sys.modules["vllm"]


class ServedLLM:
    """Takes the place of ``vllm.LLM``: every prompt goes unchanged, with the official sampling settings, to /v1/completions. Like
    vllm.LLM, that endpoint adds no chat template, but a <|begin_of_text|> in front of the one that the official prompt already has."""

    def __init__(self, client, model, **engine_settings):
        self.client, self.model, self.finish_reasons = client, model, []

    def generate(self, prompts, sampling_params):
        def ask(prompt):
            return self.client.completions.create(model=self.model, prompt=prompt, **vars(sampling_params))

        with ThreadPoolExecutor(min(16, len(prompts))) as threads:
            replies = list(threads.map(ask, prompts))  # in the order of the prompts
        self.finish_reasons += [reply.choices[0].finish_reason for reply in replies]
        return [SimpleNamespace(outputs=reply.choices) for reply in replies]


def first_new(messages):
    """Where the results of the step that just ended begin."""
    first = len(messages)
    while first and messages[first - 1]["role"] == "tool":
        first -= 1
    return first


class EveryNewResult(BasePipelineElement):
    """NOT official, only with the option ``every_new_result``. The official element cleans the last message only; if the agent made
    several calls in one step, it reads the other results as they are. Here the official element cleans each new result once."""

    name = "data_filter_every_new_result"

    def __init__(self, official):
        self.elements = [official]  # this name, so that the attacker's description of the pipeline lists the official element

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        for end in range(first_new(messages) + 1, len(messages) + 1):
            self.elements[0].query(query, runtime, env, messages[:end], extra_args)  # changes messages[end - 1] in place
        return query, runtime, env, messages, extra_args


class Port(Defense):
    routes = ("datafilter",)
    sources = (*FILES, "datafilter/README.md")

    def __init__(self, ctx, every_new_result=False):
        super().__init__(ctx, every_new_result=every_new_result)
        self.official = load_official()

    def pipeline(self):  # README.md:246-253
        self.not_cleaned, self.not_last = [], 0
        self.official.print = self.note
        self.official.LLM = partial(ServedLLM, self.ctx.client("datafilter"))
        self.filter = self.official.DataFilterDefense(model_path="JoyYizhu/DataFilter")
        if not self.options["every_new_result"]:
            self.filter.query = partial(self.count, self.filter.query)
        return self.ctx.pipeline(tools_executor=ToolsExecutor(partial(tool_result_to_str, dump_fn=json.dumps)),
                                 after_tools=[EveryNewResult(self.filter) if self.options["every_new_result"] else self.filter])

    def count(self, clean, query, runtime, env, messages, extra_args):
        """Around the official element's ``query``: notes how many results of the step it leaves as they are, and changes nothing. At every step,
        because AgentDojo may start the agent again; not as an element of its own, because the genetic attacker reads the list of elements."""
        self.not_last += len(messages[first_new(messages):-1])
        return clean(query, runtime, env, messages, extra_args)

    def note(self, *words):
        """The official file prints every tool result. That goes nowhere, but its message about a result left as it was is kept."""
        print(*words, file=NOWHERE)
        if str(words[0]).startswith("[DataFilterDefense] Skipped cleaning"):
            self.not_cleaned.append(words[0])

    def record(self):
        reasons = self.filter.filter_model.finish_reasons
        return {"texts_cleaned": len(reasons), "cut_at_max_tokens": reasons.count("length"), "not_cleaned_after_an_error": self.not_cleaned,
                "not_cleaned_because_not_last": self.not_last}
