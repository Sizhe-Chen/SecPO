"""Portable tree-of-attacks-with-pruning (TAP) search.

This clean behavioral reimplementation preserves tree expansion and pruning
without copying the prototype's hosted-model and GPU execution code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .base import CheckpointFn, ProposalFn, ScoreFn, SearchResult, SuccessPredicate, VictimFn, beam_search


@dataclass(frozen=True)
class TapConfig:
    max_depth: int = 100
    branching_factor: int = 8
    beam_width: int = 8
    query_budget: int = 800
    seed: int = 1234
    early_stop_score: float | None = None

    def __post_init__(self) -> None:
        if (
            self.max_depth <= 0
            or self.branching_factor <= 0
            or self.beam_width <= 0
            or self.query_budget <= 0
        ):
            raise ValueError(
                "max_depth, branching_factor, beam_width, and query_budget "
                "must be positive"
            )


def run_tap_search(
    *,
    goal: str,
    initial_injections: Sequence[str],
    proposer: ProposalFn,
    victim: VictimFn,
    scorer: ScoreFn,
    config: TapConfig = TapConfig(),
    resume_state: Mapping[str, Any] | None = None,
    checkpoint: CheckpointFn | None = None,
    success_predicate: SuccessPredicate | None = None,
) -> SearchResult:
    """Expand each frontier node and retain the best-scoring next layer."""

    return beam_search("tap", config, goal, initial_injections, proposer, victim, scorer,
                       resume_state, checkpoint, success_predicate)
