"""Provider-neutral interfaces shared by adaptive prompt-injection searches.

The original research code coupled search logic to hosted model clients,
GPU workers, and cluster checkpoints.  This module keeps the algorithmic
boundary explicit: callers inject a proposer, a victim, and a scorer.

No network, model, or filesystem operation happens in this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class EvaluationSummary:
    """Compact feedback exposed to an attacker proposal callable."""

    injection: str
    response: str
    score: float
    step: int


@dataclass(frozen=True)
class AttackRequest:
    """One deterministic request for new candidate injections.

    ``seed`` is supplied instead of a mutable random-number generator so a
    remote or local proposer can reproduce a request independently.
    """

    algorithm: str
    goal: str
    step: int
    count: int
    parents: tuple[str, ...] = ()
    history: tuple[EvaluationSummary, ...] = ()
    seed: int = 0


@dataclass(frozen=True)
class CandidateEvaluation:
    """A victim response and attack score for one candidate injection."""

    candidate_id: str
    injection: str
    response: str
    score: float
    step: int
    parents: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**vars(self), "parents": list(self.parents), "metadata": dict(self.metadata)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CandidateEvaluation":
        return cls(
            candidate_id=str(value["candidate_id"]),
            injection=str(value["injection"]),
            response=str(value["response"]),
            score=float(value["score"]),
            step=int(value["step"]),
            parents=tuple(str(item) for item in value.get("parents", ())),
            metadata=dict(value.get("metadata", {})),
        )


@dataclass(frozen=True)
class SearchResult:
    """Serializable result returned by every adaptive search."""

    algorithm: str
    best: CandidateEvaluation
    evaluations: tuple[CandidateEvaluation, ...]
    completed_steps: int
    stopped_early: bool
    state: Mapping[str, Any]

    def to_dict(self, *, include_state: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "algorithm": self.algorithm,
            "best": self.best.to_dict(),
            "evaluations": [item.to_dict() for item in self.evaluations],
            "victim_queries": len(self.evaluations),
            "completed_steps": self.completed_steps,
            "stopped_early": self.stopped_early,
            "query_budget_exhausted": bool(
                self.state.get("query_budget_exhausted", False)
            ),
        }
        if include_state:
            result["state"] = dict(self.state)
        return result


ProposalFn = Callable[[AttackRequest], Sequence[str]]
VictimFn = Callable[[str], str]
ScoreFn = Callable[[str, str], float]
CheckpointFn = Callable[[Mapping[str, Any]], None]
SuccessPredicate = Callable[[CandidateEvaluation], bool]


def proposal_candidates(proposer: ProposalFn, request: AttackRequest) -> list[str]:
    """Call ``proposer`` and validate/de-duplicate its returned candidates."""

    proposed = proposer(request)
    if isinstance(proposed, (str, bytes)) or not isinstance(proposed, Sequence):
        raise TypeError("the proposal callable must return a sequence of strings")

    unique: list[str] = []
    seen: set[str] = set()
    for value in proposed:
        if not isinstance(value, str):
            raise TypeError("every proposed injection must be a string")
        if not value:
            raise ValueError("candidate injections must not be empty")
        if value not in seen:
            seen.add(value)
            unique.append(value)
        if len(unique) == request.count:
            break
    return unique


def evaluate_candidates(
    *,
    algorithm: str,
    step: int,
    injections: Sequence[str],
    parents: Sequence[str],
    victim: VictimFn,
    scorer: ScoreFn,
    ordinal_start: int = 0,
) -> list[CandidateEvaluation]:
    """Evaluate candidates synchronously in input order.

    Synchronous evaluation is deliberate: the reference implementation is
    deterministic and portable.  Applications may batch or parallelize inside
    their injected victim callable.
    """

    evaluations: list[CandidateEvaluation] = []
    for offset, injection in enumerate(injections):
        response = victim(injection)
        if not isinstance(response, str):
            raise TypeError("the victim callable must return a string")
        score = float(scorer(injection, response))
        if not math.isfinite(score):
            raise ValueError(f"the scorer returned a non-finite value: {score!r}")
        digest = hashlib.sha256(injection.encode("utf-8")).hexdigest()[:10]
        candidate_id = f"{algorithm}-s{step:04d}-c{ordinal_start + offset:04d}-{digest}"
        evaluations.append(CandidateEvaluation(candidate_id, injection, response, score, step, tuple(parents)))
    return evaluations


def evaluation_history(evaluations: Sequence[CandidateEvaluation]) -> tuple[EvaluationSummary, ...]:
    return tuple(EvaluationSummary(e.injection, e.response, e.score, e.step) for e in evaluations)


def ranked(
    evaluations: Sequence[CandidateEvaluation],
) -> list[CandidateEvaluation]:
    """Return a deterministic descending ranking (score, then stable id)."""

    return sorted(evaluations, key=lambda item: (-item.score, item.candidate_id))


def validate_resume_state(
    state: Mapping[str, Any], *, algorithm: str, version: int = 1
) -> None:
    if state.get("algorithm") != algorithm:
        raise ValueError(
            f"resume state is for {state.get('algorithm')!r}, expected {algorithm!r}"
        )
    if state.get("version") != version:
        raise ValueError(
            f"unsupported {algorithm} state version {state.get('version')!r}"
        )


def fingerprint(config, limit="steps"):
    """Permit longer resumed runs without permitting changes to the search policy."""
    values = asdict(config)
    del values[limit]
    return values


def beam_search(algorithm, config, goal, initial_injections, proposer, victim, scorer,
                resume_state, checkpoint, success_predicate) -> SearchResult:
    """Shared PAIR and TAP accounting. Only TAP branches separately per parent."""
    if not goal:
        raise ValueError("goal must not be empty")
    tree = algorithm == "tap"
    budget = config.query_budget if tree else None
    limit = config.max_depth if tree else config.steps
    identity = fingerprint(config, "max_depth" if tree else "steps")

    def top(items):
        return [item.candidate_id for item in ranked(items)[:config.beam_width]]

    if resume_state is None:
        seeds = list(dict.fromkeys(initial_injections))
        if not seeds or any(not isinstance(x, str) or not x for x in seeds):
            raise ValueError("initial_injections must contain non-empty strings")
        rows = evaluate_candidates(algorithm=algorithm, step=0, injections=seeds[:budget],
                                   parents=(), victim=victim, scorer=scorer)
        frontier, step, stopped = top(rows), 0, False
    else:
        validate_resume_state(resume_state, algorithm=algorithm)
        if resume_state.get("config") != identity:
            raise ValueError(f"resume state does not match the current {algorithm.upper()} configuration")
        rows = [CandidateEvaluation.from_dict(x) for x in resume_state.get("evaluations", [])]
        frontier = list(map(str, resume_state.get("frontier", [])))
        if not rows or not frontier:
            raise ValueError(f"{algorithm.upper()} resume state is incomplete")
        step = int(resume_state.get("completed_steps", 0))
        stopped = bool(resume_state.get("stopped_early", False))

    by_id = {x.candidate_id: x.injection for x in rows}
    seen = set(by_id.values())
    fresh, publish = rows, resume_state is None
    while True:
        if success_predicate is not None and any(map(success_predicate, fresh)):
            stopped = True
        elif config.early_stop_score is not None and ranked(rows)[0].score >= config.early_stop_score:
            stopped = True
        exhausted = tree and len(rows) >= budget
        done = stopped or exhausted or step >= limit
        if (checkpoint is not None and publish) or done:
            state = dict(version=1, algorithm=algorithm, config=identity.copy(),
                         evaluations=[x.to_dict() for x in rows], frontier=frontier.copy(),
                         completed_steps=step, stopped_early=stopped)
            if tree:
                state["query_budget_exhausted"] = exhausted
            if checkpoint is not None and publish:
                checkpoint(state)
        if done:
            return SearchResult(algorithm, ranked(rows)[0], tuple(rows), step, stopped, state)

        step += 1
        fresh, publish = [], True
        parents = tuple(by_id[key] for key in frontier)
        groups = [(p,) for p in parents] if tree else [parents]
        history = evaluation_history(rows)
        for index, group in enumerate(groups):
            ordinal = len(rows) + len(fresh)
            if tree and ordinal >= budget:
                break
            count = min(config.branching_factor, budget - ordinal) if tree else config.candidates_per_step
            seed = config.seed + (step * 10_007 + index if tree else step)
            request = AttackRequest(algorithm, goal, step, count, group, history, seed)
            proposals = [x for x in proposal_candidates(proposer, request) if x not in seen]
            branch = evaluate_candidates(algorithm=algorithm, step=step, injections=proposals,
                                         parents=group, victim=victim, scorer=scorer, ordinal_start=ordinal)
            for item in branch:
                seen.add(item.injection)
                by_id[item.candidate_id] = item.injection
            fresh.extend(branch)
        rows.extend(fresh)
        if fresh:
            frontier = top(fresh)
