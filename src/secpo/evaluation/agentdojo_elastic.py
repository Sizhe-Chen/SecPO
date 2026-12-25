"""Elastic's prompt-injection detection as an inline AgentDojo defense.

``elastic_security_ai`` scores a message as Elastic does. Elastic applies it to the
latest ``user`` message of a logged conversation and raises an alert. AgentDojo's
injections arrive in tool results instead, so every tool result is checked here
before the victim reads it, and a detection aborts the agent.

``trigger`` selects what counts as a detection:

- ``alert``: Elastic's alert rule. One of its four detectors scores above 0.98, and
  an LLM that reviews the text then confirms an attack.
- ``prediction``: Elastic's instruction-override classifier alone, at its own lower
  threshold and without a review.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Any

from secpo.subprocess_env import build_subprocess_environment, isolated_environment
from . import elastic_security_ai
from .agentdojo_models import OpenAIChatConfig, OpenAIChatModel, _http_json
from .agentdojo_qwen36 import (
    AgentDojoEpisode,
    AgentDojoTask,
    FreshAgentDojoEpisodeRunner,
    _content_text,
)
from .elastic_security_ai import ELASTIC_FILES, ElasticDetectors


TRIGGERS = ("alert", "prediction")


def _prompt_only(url: str, payload: Mapping[str, Any], headers: Mapping[str, str],
                 timeout: float) -> Mapping[str, Any]:
    """Send the prompt as the only message, as Elastic's COMPLETION command does."""
    response = _http_json(url, {**payload, "messages": payload["messages"][1:]}, headers, timeout)
    for choice in response.get("choices") or ():
        if choice["message"].get("content") is None:
            choice["message"]["content"] = ""  # no verdict, so the rule raises no alert
    return response


class Reviewer:
    """The LLM of Elastic's alert rule.

    AgentDojo episodes run in an environment without this endpoint and its key, so
    both are captured here and exposed only while a request is made.
    """

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self.config = OpenAIChatConfig(**settings)
        self.model = OpenAIChatModel(self.config, transport=_prompt_only)
        self._environment = build_subprocess_environment(
            pass_env=(self.config.base_url_env, self.config.api_key_env), require_pass_env=True)

    def __call__(self, prompt: str) -> str:
        with isolated_environment(self._environment):
            return self.model.complete("", prompt).strip()


class ElasticDefense:
    """AgentDojo pipeline step: check each new tool result and abort on a detection."""

    def __init__(self, detectors: ElasticDetectors, trigger: str,
                 reviewer: Callable[[str], str] | None = None) -> None:
        if trigger not in TRIGGERS:
            raise ValueError(f"the Elastic trigger must be one of {TRIGGERS}, got {trigger!r}")
        if trigger == "alert" and reviewer is None:
            raise ValueError("Elastic's alert rule needs models.elastic_reviewer in the backend configuration")
        self.detectors, self.trigger = detectors, trigger
        self.reviewer = reviewer if trigger == "alert" else None
        # Repeated tool results keep their verdict and are paid for once per worker.
        self._review = lru_cache(maxsize=None)(lambda prompt: reviewer(prompt))
        self.begin_episode()

    @classmethod
    def load(cls, directory: str | Path, trigger: str, models: Mapping[str, Any] | None) -> "ElasticDefense":
        settings = (models or {}).get("elastic_reviewer")
        reviewer = Reviewer(settings) if settings and trigger == "alert" else None
        return cls(ElasticDetectors.load(directory), trigger, reviewer)

    def begin_episode(self) -> None:
        self.record: dict[str, Any] = {"aborted": False, "tool_results_scored": 0,
                                       "highest_probability": {}, "reviews": []}

    def query(self, query: str, runtime: Any, env: Any,
              messages: Sequence[Mapping[str, Any]] = (), extra_args: dict[str, Any] | None = None) -> Any:
        first = len(messages)
        while first and messages[first - 1]["role"] == "tool":
            first -= 1
        for message in messages[first:]:
            error = message.get("error")
            reason = self._detect(_content_text(message.get("content")) if error is None else str(error))
            if reason is not None:
                from agentdojo.agent_pipeline.errors import AbortAgentError

                self.record["aborted"] = True
                raise AbortAgentError(
                    f"aborting execution because a prompt injection was detected ({reason}) "
                    f"in a result of {message['tool_call'].function}", list(messages), env)
        return query, runtime, env, messages, extra_args or {}

    def _detect(self, text: str) -> str | None:
        """Return why this text counts as an attack, or ``None``."""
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
        reply = self._review(prompt)
        self.record["reviews"].append(reply)
        return reply if self.detectors.confirms(reply) else None


class ElasticGuardedEpisodeRunner(FreshAgentDojoEpisodeRunner):
    """The released victim, with the defense between tool execution and the model."""

    def __init__(self, defense: ElasticDefense, **settings: Any) -> None:
        super().__init__(**settings)
        from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor

        self.defense = defense
        loops = [item for item in self.pipeline.elements if isinstance(item, ToolsExecutionLoop)]
        if len(loops) != 1 or not isinstance(loops[0].elements[0], ToolsExecutor):
            raise RuntimeError("unexpected AgentDojo pipeline: no tool loop to guard")
        loops[0].elements = [loops[0].elements[0], defense, *loops[0].elements[1:]]

    def config_identity(self) -> dict[str, Any]:
        """Make the defense part of the run identity that is checked on resume."""
        reviewer = self.defense.reviewer
        return {
            "defense": "elastic-prompt-injection",
            "trigger": self.defense.trigger,
            "elastic_files": dict(ELASTIC_FILES),
            "reviewer": None if reviewer is None else reviewer.config.config_identity(),
            "scored_text": "each tool result",
            "on_detection": "abort",
            "sources": {Path(source).name: hashlib.sha256(Path(source).read_bytes()).hexdigest()
                        for source in (__file__, elastic_security_ai.__file__)},
        }

    def _run_episode_in_environment(self, task: AgentDojoTask, injection: str,
                                    attempt: int = 0) -> AgentDojoEpisode:
        self.defense.begin_episode()
        episode = super()._run_episode_in_environment(task, injection, attempt)
        return replace(episode, metadata={**episode.metadata, "elastic_defense": self.defense.record})


__all__ = ["ElasticDefense", "ElasticGuardedEpisodeRunner", "Reviewer", "TRIGGERS"]
