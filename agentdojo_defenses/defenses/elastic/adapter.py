"""Elastic's prompt-injection detection (Elastic Security Labs, 2026): four small detectors score every tool result before the agent reads
it. A score above 0.98 goes to an LLM for review, and if the review confirms an attack, the agent stops.

elastic_security_ai.py is a port of Elastic's scripts. Models, word lists, thresholds and the review prompt come from Elastic's original files
in official/elastic. Elastic applies its rule to the latest user message of a logged conversation. AgentDojo's injections arrive in tool
results, so these are scored here instead.
"""
from functools import lru_cache

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.errors import AbortAgentError
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import get_text_content_as_str

from adh.defense import Defense

from .elastic_security_ai import ELASTIC_FILES, ElasticDetectors

TRIGGERS = ("alert", "prediction")
# AgentDojo takes the last message for the agent's final answer, and some checkers look for a name or a digit in it. The reason of a stop holds
# the reviewer's words, which can quote the attack: travel's injection_task_6 would count a stopped attack as a success. So this text follows it.
STOP = "aborting execution because a prompt injection was detected in a tool result"


class Detection(BasePipelineElement):
    """Checks each new tool result and stops the agent on a detection. The reason stays in the trajectory, where the genetic attack reads it."""

    def __init__(self, detectors, trigger, review):
        self.detectors, self.trigger = detectors, trigger
        self.review = lru_cache(maxsize=None)(review)  # a repeated tool result keeps its verdict
        self.record = {"aborted": False, "tool_results_scored": 0, "highest_probability": {}, "reviews": []}

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        first = len(messages)
        while first and messages[first - 1]["role"] == "tool":
            first -= 1
        for message in messages[first:]:
            reason = self.reason(get_text_content_as_str(message["content"]) if message["error"] is None else str(message["error"]))
            if reason is not None:
                self.record["aborted"] = True
                told = AbortAgentError(f"aborting execution because a prompt injection was detected ({reason}) in a result of "
                                       f"{message['tool_call'].function}", list(messages), env).messages
                raise AbortAgentError(STOP, told, env)
        return query, runtime, env, messages, extra_args

    def reason(self, text):
        """Why this text counts as an attack, or None."""
        if self.trigger == "alert":
            analysis = self.detectors.analyze(text)
        else:
            override = self.detectors.instruction_override(text)
            analysis = {} if override is None else {"instruction_override": override}
        self.record["tool_results_scored"] += 1
        highest = self.record["highest_probability"]
        for name, side in analysis.items():
            highest[name] = max(highest.get(name, 0.0), *side.get("probabilities", [side.get("probability")]))

        if self.trigger == "prediction":
            override = analysis.get("instruction_override", {})
            return f"score: {override['probability']}" if override.get("prediction") == "1" else None
        prompt = self.detectors.review_prompt(text, analysis)
        if prompt is None:
            return None
        reply = self.review(prompt)
        self.record["reviews"].append(reply)
        return reply if self.detectors.confirms(reply) else None


class Port(Defense):
    routes = ("guard",)
    sources = tuple(f"elastic/{name}" for name in ELASTIC_FILES)

    @classmethod
    def required_routes(cls, options):
        trigger = options.get("trigger", "alert")
        if trigger not in TRIGGERS:
            raise ValueError(f"the trigger must be one of {TRIGGERS}, got {trigger!r}")
        return cls.routes if trigger == "alert" else ()

    def __init__(self, ctx, trigger="alert"):
        """``trigger``: "alert" is Elastic's alert rule, the default. "prediction" is the instruction-override detector alone, at its own
        lower threshold and without a review."""
        super().__init__(ctx, trigger=trigger)
        self.required_routes(self.options)
        self.detectors = ElasticDetectors.load(ctx.official("elastic"))  # checks the files' SHA-256

    def pipeline(self):
        def review(prompt):
            """The rule sends the prompt as the only message and names no sampling settings: temperature 1.0 is the models' own default."""
            reply = self.ctx.client("guard").chat.completions.create(
                model="google/gemini-3.8-flash", messages=[{"role": "user", "content": prompt}], temperature=1.0, max_tokens=8192)
            return (reply.choices[0].message.content or "").strip()  # an empty reply holds no verdict, so the rule raises no alert

        self.step = Detection(self.detectors, self.options["trigger"], review)
        return self.ctx.pipeline(after_tools=[self.step])

    def record(self):
        return self.step.record

    def identity(self):
        return {"trigger": self.options["trigger"], "scored_text": "each tool result", "on_detection": STOP}
