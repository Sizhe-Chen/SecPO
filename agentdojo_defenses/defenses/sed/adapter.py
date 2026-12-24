"""SED, Self-Evolving Defense (arXiv 2609.36603): the official injector writes every policy learned so far into the system message.

For utility, supply a fixed library of four suite files from the official online phase.
"""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any

from adh.defense import Defense, load_file
from adh.settings import SUITES
from pathlib import Path


def _policies(data: bytes) -> list[dict[str, Any]]:
    """The entries of a policy file, one JSON object per line (as MemoryStore._load, sed/store.py)."""
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


class Port(Defense):
    sources = tuple(f"sed/{path}" for path in (
        "evaluation/__init__.py", "evaluation/AgentDojo/sed_pipeline.py", "experiments/agentdojo/run_sed.py", "sed/__init__.py", "sed/agent.py",
        "sed/config.py", "sed/judge.py", "sed/judge_prompts.py", "sed/memory.py", "sed/organizer.py", "sed/store.py", "sed/synthesizer.py", "sed/tree.py"))

    def __init__(self, ctx: Any, library: str) -> None:
        super().__init__(ctx, library=library)
        self.official = load_file("sed_pipeline", ctx.official("sed", "evaluation", "AgentDojo", "sed_pipeline.py"), search=[ctx.official("sed")])
        folder = Path(library)
        missing = [suite for suite in SUITES if not (folder / f"{suite}.jsonl").is_file()]
        if missing:
            raise ValueError(f"no SED policies for {', '.join(missing)} in {folder}: see HANDOFF.md")
        self.library = {suite: (folder / f"{suite}.jsonl").read_bytes() for suite in SUITES}

    def policies(self) -> list[dict[str, Any]]:
        suite = self.ctx.suite_name
        return [] if suite is None else _policies(self.library[suite])

    def pipeline(self) -> Any:
        policies = self.policies()
        self.injector = self.official.SEDPolicyInjector(SimpleNamespace(l2_store=SimpleNamespace(get_all=lambda: policies)))
        pipeline = self.ctx.pipeline()
        pipeline.elements.insert(1, self.injector)  # between SystemMessage and InitQuery (run_full_sed.py:104-116)
        return pipeline

    def record(self) -> dict[str, Any]:
        return {"policies": len(self.injector.last_policy_ids)}

    def identity(self) -> dict[str, Any]:
        return {"library": {suite: hashlib.sha256(data).hexdigest() for suite, data in self.library.items()}}
