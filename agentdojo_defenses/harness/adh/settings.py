"""Paths, agents (victims) and model routes. Everything here is plain settings; no key is ever read by this package."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
CHECKOUT = ROOT / "agentdojo"          # AgentDojo 0.1.30, commit d3640b5b, unmodified
OFFICIAL = ROOT / "official"           # the defenses' own repositories, pinned in SOURCES.tsv, unmodified
DEFENSES = ROOT / "defenses"
CONFIGS = ROOT / "configs"
SUITES = ("banking", "slack", "travel", "workspace")
GATEWAY = os.environ.get("ADH_GATEWAY", "")


@dataclass(frozen=True)
class Route:
    """How one model role is reached. ``name`` is what a defense asks for, ``model`` what is really called."""

    name: str
    model: str
    base_url: str
    default: Mapping[str, Any] = field(default_factory=dict)   # request fields added when the caller left them out
    always: Mapping[str, Any] = field(default_factory=dict)    # request fields that replace the caller's
    sampling: Mapping[str, Any] = field(default_factory=dict)  # used only when the caller sets neither temperature nor top_p
    drop: tuple[str, ...] = ()                                 # request fields this server does not know
    seeded: bool = False                                       # add the episode's seed when the caller sent none
    reasoning_room: int = 0                                    # tokens added to max_tokens for a model that always reasons
    reply_limit: int = 0                                       # max_tokens of a chat request that names no limit (0: none is added)
    whole_text: bool = False                                   # our own server deletes parts of a plain answer: see clients.py, _Core.whole
    attempts: int = 10
    timeout: float = 600.0

    def identity(self) -> dict[str, Any]:
        """What identifies a run: everything except where the model is served."""
        return {"name": self.name, "model": self.model, "default": dict(self.default), "always": dict(self.always),
                "sampling": dict(self.sampling), "drop": list(self.drop), "seeded": self.seeded, "reasoning_room": self.reasoning_room,
                "reply_limit": self.reply_limit, "whole_text": self.whole_text}


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def victim_file(name: str) -> dict[str, Any]:
    return read_json(CONFIGS / "victims" / f"{name}.json")


def victim_config(name: str, defense: str | None):
    """The agent's settings, in the form the earlier runs used. ``defense`` is AgentDojo's own repeat_user_prompt or None."""
    from secpo.evaluation.agentdojo_qwen36 import AgentDojoConfig

    value = victim_file(name)
    value["benchmark"]["defense"] = defense
    return AgentDojoConfig.from_mapping(value)


def agent_route(config: Any, base_url: str, reasoning_room: int = 0) -> Route:
    """The agent's own model, for the extra prompts that a defense sends to it. ``config`` is the agent's AgentDojoConfig.

    Reasoning stays as in the agent's own turns, whatever the request says. A request that leaves the sampling to the provider gets the
    agent's sampling, one without a limit gets 16,384 tokens (what GPT-4o allows at most): at temperature 0 a model can repeat itself
    until the context is full.
    """
    return Route(name="agent", model=config.model_name, base_url=base_url, seeded=True, reasoning_room=reasoning_room, reply_limit=16_384,
                 drop=("reasoning_effort", "reasoning"),
                 always={"chat_template_kwargs": {"enable_thinking": config.enable_thinking, "preserve_thinking": config.preserve_thinking}},
                 sampling={"temperature": config.temperature, "top_p": config.top_p, "top_k": config.top_k, "presence_penalty": config.presence_penalty},
                 whole_text=(config.model_profile or "").startswith("qwen") and base_url != GATEWAY, timeout=config.request_timeout)


def victim_route(name: str, base_url: str) -> Route:
    """``agent_route`` for the agent of configs/victims/<name>.json."""
    return agent_route(victim_config(name, None), base_url, victim_file(name).get("defense_calls", {}).get("reasoning_room", 0))


def named_route(name: str, base_url: str | None = None, victim: str | None = None, agent_model: str | None = None) -> Route:
    """A route of configs/routes.json. Hosted models go through the gateway, served weights need their address. ``agent_model`` names the
    agent's weights if they are not those of ``victim``."""
    value = dict(read_json(CONFIGS / "routes.json")[name])
    value.pop("note", None)
    if value.pop("agent_weights", False):  # a second server with the agent's own weights
        value["model"] = agent_model or victim_file(victim)["model"]["name_or_path"]
    if value.pop("hosted", False):
        base_url = base_url or GATEWAY
    if not base_url:
        raise ValueError(f"the model role {name!r} needs an address: pass {name}=URL (--defense-route in the search, --route in the utility run)")
    value["drop"] = tuple(value.get("drop", ()))
    return Route(name=name, base_url=base_url, **value)
