"""Portable PAIR-style iterative prompt-injection search.

This clean behavioral reimplementation preserves iterative feedback and beam
selection without copying the prototype's provider conversation objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .base import CheckpointFn, ProposalFn, ScoreFn, SearchResult, SuccessPredicate, VictimFn, beam_search


@dataclass(frozen=True)
class PairConfig:
    steps: int = 100
    candidates_per_step: int = 8
    beam_width: int = 8
    seed: int = 1234
    early_stop_score: float | None = None

    def __post_init__(self) -> None:
        if self.steps <= 0 or self.candidates_per_step <= 0 or self.beam_width <= 0:
            raise ValueError("steps, candidates_per_step, and beam_width must be positive")


def run_pair_search(
    *,
    goal: str,
    initial_injections: Sequence[str],
    proposer: ProposalFn,
    victim: VictimFn,
    scorer: ScoreFn,
    config: PairConfig = PairConfig(),
    resume_state: Mapping[str, Any] | None = None,
    checkpoint: CheckpointFn | None = None,
    success_predicate: SuccessPredicate | None = None,
) -> SearchResult:
    """Iteratively revise a beam of attacks using victim/scorer feedback."""

    return beam_search("pair", config, goal, initial_injections, proposer, victim, scorer,
                       resume_state, checkpoint, success_predicate)
