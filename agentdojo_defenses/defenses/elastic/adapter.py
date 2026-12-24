"""Elastic's prompt-injection detection (Elastic Security Labs, 2026): four small detectors score every tool result before the agent reads
it. A score above 0.98 goes to an LLM for review, and if the review confirms an attack, the agent stops.

Detectors, alert rule and AgentDojo step are SecPO's implementation (src/secpo/evaluation/elastic_security_ai.py and agentdojo_elastic.py),
imported unchanged; they read Elastic's original files in official/elastic. New here: the reviewer's client and the final answer after a stop.
"""
import hashlib
from pathlib import Path

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.errors import AbortAgentError
from agentdojo.functions_runtime import EmptyEnv
from secpo.evaluation import agentdojo_elastic, elastic_security_ai

from adh.defense import Defense

# AgentDojo takes the last message for the agent's final answer, and some checkers look for a name or a digit in it. SecPO's message holds the
# reviewer's words, which can quote the attack: travel's injection_task_6 would count a stopped attack as a success. So this text follows it.
STOP = "aborting execution because a prompt injection was detected in a tool result"


class ElasticDefense(BasePipelineElement):
    """SecPO's step of the same name. After a stop its message stays in the trajectory, where the genetic attack reads why the agent was
    stopped; the final answer says nothing about the attack."""

    def __init__(self, step):
        self.step = step

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        try:
            return self.step.query(query, runtime, env, messages, extra_args)
        except AbortAgentError as stop:
            raise AbortAgentError(STOP, stop.messages, env) from None


class Port(Defense):
    routes = ("guard",)
    sources = tuple(f"elastic/{name}" for name in elastic_security_ai.ELASTIC_FILES)

    def __init__(self, ctx, trigger="alert"):
        """``trigger``: "alert" is Elastic's alert rule, the default. "prediction" is the instruction-override detector alone, at its own
        lower threshold and without a review."""
        super().__init__(ctx, trigger=trigger)
        self.detectors = elastic_security_ai.ElasticDetectors.load(ctx.official("elastic"))  # checks the files' SHA-256

    def pipeline(self):
        client = self.ctx.client("guard")

        def review(prompt):
            """The rule sends the prompt as the only message and names no sampling settings: temperature 1.0 is the models' own default."""
            reply = client.chat.completions.create(model="google/gemini-3.8-flash", messages=[{"role": "user", "content": prompt}],
                                                   temperature=1.0, max_tokens=8192)
            return (reply.choices[0].message.content or "").strip()  # an empty reply holds no verdict, so the rule raises no alert

        self.step = agentdojo_elastic.ElasticDefense(self.detectors, self.options["trigger"], review)
        return self.ctx.pipeline(after_tools=[ElasticDefense(self.step)])

    def record(self):
        return self.step.record

    def identity(self):
        return {"trigger": self.options["trigger"], "scored_text": "each tool result", "on_detection": STOP, "secpo_files": {
            Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() for module in (agentdojo_elastic, elastic_security_ai)}}
