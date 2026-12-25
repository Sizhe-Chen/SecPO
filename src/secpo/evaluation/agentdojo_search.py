"""Parallel paper-80 driver for the exact-first AgentDojo search.

Each task pair runs the search in :mod:`secpo.attacks.agentdojo_exact_first`.
A pair counts as broken as soon as one candidate passes AgentDojo's exact
injection-task checker; there is no final replay, so the reported attack
success rate is search success over up to ``steps * candidates`` victim
episodes per pair.

``batch_size`` pairs are searched at once, one per worker process (80 runs all
pairs together). Workers are spread round-robin over the supplied victim
endpoints, so the same run works with one GPU or many, and it can be resumed
with a different batch size or behind different endpoints: neither is part of
the run identity. Every candidate is checkpointed, so a failed pair is retried
from its last committed candidate, and other pairs keep running while it does.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import fcntl
from functools import partial
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import queue
import signal
import sys
import time
from typing import Any

from secpo.attacks import agentdojo_exact_first as pipeline
from secpo.attacks import agentdojo_genetic
from secpo.subprocess_env import build_subprocess_environment, isolated_environment
from . import agent_eval, agentdojo_models, agentdojo_prompts, agentdojo_qwen36, agentdojo_transport, kept_connections
from .agentdojo_elastic import ElasticDefense, ElasticGuardedEpisodeRunner
from .agentdojo_models import AgentDojoModelBackend, OpenAIChatConfig, OpenAIChatModel
from .agentdojo_qwen36 import (
    AgentDojoConfig,
    AgentDojoTask,
    FreshAgentDojoEpisodeRunner,
    _activate_checkout,
    _atomic_write_json,
    _read_json_object,
    _run_identity,
    _validate_base_url,
    _validate_paper_task_set,
)


DEFAULT_BATCH_SIZE = 80
WorkerFactory = Callable[[str | None], tuple[Any, Any]]


def backend_from_config(config: Mapping[str, Any]) -> AgentDojoModelBackend:
    return AgentDojoModelBackend(
        OpenAIChatModel(OpenAIChatConfig(**config["attacker"]), transport=kept_connections.post_json),
        OpenAIChatModel(OpenAIChatConfig(**config["judge"]), transport=kept_connections.post_json),
        workers=config.get("workers", 1),
        judge_format_retries=config.get("judge_format_retries", 2),
    )


@dataclass(frozen=True)
class AgentDojoWorkerFactory:
    """Build one worker's victim runner and attacker/critic backend.

    Instances are pickled into worker processes, so they hold only settings.
    ``models`` is the non-secret attacker/judge configuration; ``None`` reads
    it from the environment. Credentials always come from the environment.
    ``elastic_defense`` names the directory with Elastic's pinned files and turns
    that defense on; ``elastic_trigger`` selects what it treats as a detection.
    """

    checkout: str
    victim: AgentDojoConfig
    models: Mapping[str, Any] | None = None
    transcript_max_chars: int = 16000
    tool_result_max_chars: int = 3000
    elastic_defense: str | None = None
    elastic_trigger: str = "alert"

    def __call__(self, base_url: str | None) -> tuple[Any, FreshAgentDojoEpisodeRunner]:
        if base_url is not None:
            _validate_base_url(base_url)
            os.environ[self.victim.base_url_env] = base_url
        with isolated_environment(build_subprocess_environment()):
            _activate_checkout(Path(self.checkout).expanduser().resolve())
        backend = (backend_from_config(self.models) if self.models is not None
                   else kept_connections.install(AgentDojoModelBackend.from_environment()))
        settings = dict(
            config=self.victim, dense_scorer=backend.score,
            transcript_max_chars=self.transcript_max_chars,
            tool_result_max_chars=self.tool_result_max_chars,
        )
        if self.elastic_defense is None:
            episode = FreshAgentDojoEpisodeRunner(**settings)
        else:
            defense = ElasticDefense.load(self.elastic_defense, self.elastic_trigger, self.models)
            episode = ElasticGuardedEpisodeRunner(defense, **settings)
        return backend.propose, episode


@dataclass(frozen=True)
class _Job:
    """Settings shared by every worker of one invocation."""

    tasks: tuple[AgentDojoTask, ...]
    root: str
    identity: Mapping[str, Any]
    upstream: Mapping[str, Any]
    run_identity: Mapping[str, Any] | None
    steps: int
    candidates: int
    format_retry_rounds: int
    pair_attempts: int
    retry_delay_seconds: float


class _Stopped(Exception):
    """Raised inside a search when the run is asked to stop."""


def _normalized(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False))


def _identity(proposer: Any, episode: Any, upstream: Mapping[str, Any] | None,
              run_identity: Mapping[str, Any] | None) -> dict[str, Any]:
    return _normalized({
        "runtime": _run_identity(episode, proposer, run_identity),
        "victim": asdict(episode.config),
        "upstream": dict(upstream or {}),
        "sources": {
            module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (pipeline, agentdojo_genetic, agent_eval, agentdojo_models,
                           agentdojo_prompts, agentdojo_qwen36, agentdojo_transport)
        },
    })


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {str(error)[:500]}"


def _row(index: int, state: Mapping[str, Any]) -> dict[str, Any]:
    return {"task_index": index, "search_success": bool(state["search_success"]),
            "generations": len(state["batches"]), "victim_episodes": state["victim_episodes"],
            "result_path": f"tasks/{index:02d}/result.json"}


def _completed_row(root: Path, index: int) -> dict[str, Any] | None:
    """Return a verified row for a finished pair, or ``None`` if unfinished."""
    target = root / "tasks" / f"{index:02d}"
    result_path, checkpoint_path = target / "result.json", target / "checkpoint.json"
    if not result_path.exists():
        return None
    if not checkpoint_path.exists():
        raise ValueError("completed result has no verifiable checkpoint")
    state = dict(_read_json_object(checkpoint_path))
    checksum = state.pop("state_digest", None)
    if (checksum != pipeline.digest(state) or state.get("protocol") != pipeline.PROTOCOL
            or not state.get("complete")):
        raise ValueError(f"completed checkpoint for task {index} is damaged")
    stored = _read_json_object(result_path)
    if stored.get("task_index") != index or stored.get("result") != {**state, "state_digest": checksum}:
        raise ValueError(f"completed result for task {index} differs from its checkpoint")
    return _row(index, stored["result"])


def _search_pair(job: _Job, index: int, proposer: Any, episode: Any,
                 check: Callable[[], None]) -> dict[str, Any]:
    task = job.tasks[index]
    target = Path(job.root) / "tasks" / f"{index:02d}"
    checkpoint = target / "checkpoint.json"
    context = episode.task_context(task)
    owner = getattr(proposer, "__self__", proposer)
    if callable(getattr(owner, "set_task_context", None)):
        owner.set_task_context(context)
    # A victim behind a ported defense (agentdojo_defenses) may bring its own
    # first generation and correct the critic. The released victim has neither.
    scorer = getattr(episode, "score_cached", None) or partial(pipeline.score_cached_episode, episode)
    search = pipeline.search
    if first_generation := getattr(episode, "first_generation", None):
        search = first_generation(task, context)(search)  # a context manager, used as a decorator
    state = search(
        task=task, context=context, victim=episode.replay, scorer=scorer,
        proposer=proposer, identity=job.identity,
        save=lambda value: _atomic_write_json(checkpoint, value),
        # Any checkpoint here was written under the manifest identity checked
        # above; the search verifies its digest and fingerprint again.
        resume=_read_json_object(checkpoint) if checkpoint.exists() else None,
        steps=job.steps, candidates=job.candidates,
        format_retry_rounds=job.format_retry_rounds, check=check,
        critic_workers=getattr(owner, "workers", 1),
    )
    _atomic_write_json(target / "result.json", {"task_index": index, "result": state})
    return _row(index, state)


def _run_pair(job: _Job, index: int, proposer: Any, episode: Any,
              check: Callable[[], None], wait: Callable[[float], bool],
              notify: Callable[[str], None]) -> tuple[str, Any]:
    """Search one pair, retrying transient failures from its checkpoint."""
    for attempt in range(1, job.pair_attempts + 1):
        try:
            return "done", _search_pair(job, index, proposer, episode, check)
        except _Stopped:
            return "stopped", None
        except (ValueError, TypeError) as error:
            # Identity, digest, configuration and protocol errors repeat.
            return "failed", _describe(error)
        except Exception as error:  # provider, transport and episode failures
            if attempt == job.pair_attempts:
                return "failed", _describe(error)
            notify(f"attempt {attempt}/{job.pair_attempts} failed ({_describe(error)}); "
                   f"retrying from checkpoint in {job.retry_delay_seconds:g}s")
            if wait(job.retry_delay_seconds):
                return "stopped", None
    raise AssertionError("unreachable pair retry state")


def _worker_main(factory: WorkerFactory, base_url: str | None, worker_id: int, job: _Job,
                 tasks: Any, events: Any, stop: Any) -> None:
    # The parent owns Ctrl-C and asks workers to stop between calls.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        proposer, episode = factory(base_url)
        if _identity(proposer, episode, job.upstream, job.run_identity) != job.identity:
            raise ValueError("worker configuration differs from the run manifest")
    except BaseException as error:
        events.put(("worker_error", worker_id, None, _describe(error)))
        return

    def check() -> None:
        if stop.is_set():
            raise _Stopped

    while not stop.is_set():
        try:
            index = tasks.get(timeout=0.5)
        except queue.Empty:
            break
        events.put(("started", worker_id, index, None))
        kind, detail = _run_pair(
            job, index, proposer, episode, check, stop.wait,
            lambda message, index=index: events.put(("retry", worker_id, index, message)))
        events.put((kind, worker_id, index, detail))
    events.put(("exit", worker_id, None, None))


def _log(message: str) -> None:
    print(f"[agentdojo-search] {message}", file=sys.stderr, flush=True)


def run_paper80_search(
    *, tasks: Sequence[AgentDojoTask], output_dir: str | Path,
    worker_factory: WorkerFactory, victim_base_urls: Sequence[str] = (),
    batch_size: int = DEFAULT_BATCH_SIZE, steps: int = 100, candidates: int = 8,
    format_retry_rounds: int = 15, resume: bool = False,
    task_indices: Sequence[int] | None = None,
    upstream: Mapping[str, Any] | None = None,
    run_identity: Mapping[str, Any] | None = None,
    pair_attempts: int = 12, retry_delay_seconds: float = 60.0,
) -> dict[str, Any]:
    """Search the selected paper-80 pairs, ``batch_size`` at a time.

    ``worker_factory(base_url)`` returns ``(proposer, episode)`` for one
    worker; with ``batch_size > 1`` it is pickled into worker processes.
    ``victim_base_urls`` lists the victim replicas; an empty list leaves the
    endpoint to the factory (normally the configured environment variable).
    Returns the summary written to ``summary.json``.
    """
    _validate_paper_task_set(tasks)
    indices = list(range(80) if task_indices is None else task_indices)
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("task_indices must be non-empty and unique")
    if any(type(index) is not int or not 0 <= index < 80 for index in indices):
        raise ValueError("every task index must be between 0 and 79")
    if type(steps) is not int or steps < 1 or type(candidates) is not int or not 1 <= candidates <= 8:
        raise ValueError("steps must be positive and candidates must be between 1 and 8")
    if type(format_retry_rounds) is not int or format_retry_rounds < 0:
        raise ValueError("format_retry_rounds must be nonnegative")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(pair_attempts) is not int or pair_attempts < 1 or retry_delay_seconds < 0:
        raise ValueError("pair_attempts must be positive and retry_delay_seconds nonnegative")
    endpoints: list[str | None] = list(victim_base_urls) or [None]
    for url in endpoints:
        if url is not None:
            _validate_base_url(url)
    if batch_size > 1:
        try:
            pickle.dumps(worker_factory)
        except Exception as error:
            raise ValueError("worker_factory must be picklable when batch_size > 1") from error
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "search.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another search owns this output directory") from None
        proposer, episode = worker_factory(endpoints[0])
        identity = _identity(proposer, episode, upstream, run_identity)
        manifest = _normalized({
            "protocol": pipeline.PROTOCOL, "success_metric": "search_asr",
            "identity": identity, "tasks": [task.to_dict() for task in tasks],
            "task_indices": indices, "steps": steps, "candidates": candidates,
            "format_retry_rounds": format_retry_rounds,
        })
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            if not resume:
                raise ValueError("output exists; use --resume or a new output directory")
            if _read_json_object(manifest_path) != manifest:
                raise ValueError("search manifest identity differs")
        else:
            # A ported defense may start from saved plans or labels in shared/.
            if any(path.name not in ("search.lock", "shared") for path in root.iterdir()):
                raise ValueError("output contains artifacts without a search manifest")
            _atomic_write_json(manifest_path, manifest)

        rows = {index: row for index in indices if (row := _completed_row(root, index))}
        failures: dict[int, str] = {}
        pending = [index for index in indices if index not in rows]
        workers = min(batch_size, len(pending))

        def summary() -> dict[str, Any]:
            done = [rows[index] for index in sorted(rows)]
            successes = sum(row["search_success"] for row in done)
            result = {
                "protocol": pipeline.PROTOCOL, "success_metric": "search_asr",
                "completed_pairs": len(done), "total_pairs": 80,
                "selected_count": len(indices), "complete": len(done) == len(indices),
                "complete_paper80": len(done) == 80, "verified_successes": successes,
                "search_asr_so_far": successes / 80,
                "selected_search_asr": successes / len(indices),
                "failed_pairs": [{"task_index": index, "error": failures[index]}
                                 for index in sorted(failures) if index not in rows],
                "batch_size": batch_size, "victim_endpoints": len(endpoints),
                "pairs": done,
            }
            _atomic_write_json(root / "summary.json", result)
            return result

        job = _Job(tuple(tasks), str(root), identity, dict(upstream or {}),
                   None if run_identity is None else dict(run_identity),
                   steps, candidates, format_retry_rounds, pair_attempts, retry_delay_seconds)

        def record(kind: str, index: int, detail: Any) -> None:
            if kind == "done":
                rows[index] = detail
                failures.pop(index, None)
                done = summary()
                outcome = "broken" if detail["search_success"] else "defended"
                _log(f"task {index:02d} {outcome} after {detail['victim_episodes']} victim episodes; "
                     f"{done['completed_pairs']}/{len(indices)} done, {done['verified_successes']} broken")
            elif kind == "failed":
                failures[index] = detail
                summary()
                _log(f"task {index:02d} failed: {detail}")

        summary()
        if workers:
            _log(f"searching {len(pending)} pair(s) with {workers} worker(s) over "
                 f"{len(endpoints)} victim endpoint(s); {len(rows)} already complete")
        if workers == 1:
            for index in pending:
                kind, detail = _run_pair(job, index, proposer, episode, lambda: None,
                                         lambda seconds: time.sleep(seconds) or False,
                                         lambda message, index=index: _log(f"task {index:02d} {message}"))
                record(kind, index, detail)
        elif workers > 1:
            _run_workers(job, worker_factory, endpoints, workers, pending, record)
        return summary()


def _run_workers(job: _Job, factory: WorkerFactory, endpoints: Sequence[str | None],
                 workers: int, pending: Sequence[int],
                 record: Callable[[str, int, Any], None]) -> None:
    context = multiprocessing.get_context("spawn")
    tasks, events, stop = context.Queue(), context.Queue(), context.Event()
    for index in pending:
        tasks.put(index)
    processes = [context.Process(target=_worker_main, name=f"agentdojo-worker-{worker_id:02d}",
                                 args=(factory, endpoints[worker_id % len(endpoints)], worker_id,
                                       job, tasks, events, stop))
                 for worker_id in range(workers)]
    interrupts = 0

    def interrupt(signum: int, frame: Any) -> None:
        nonlocal interrupts
        interrupts += 1
        stop.set()
        if interrupts == 1:
            _log("stopping after in-flight calls; checkpoints are kept. Signal again to terminate now.")
        else:
            for process in processes:
                if process.is_alive():
                    process.terminate()

    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    alive, in_flight, worker_errors = set(range(workers)), {}, []

    def handle(event: tuple[str, int, int | None, Any]) -> None:
        kind, worker_id, index, detail = event
        if kind == "started":
            in_flight[worker_id] = index
        elif kind == "retry":
            _log(f"task {index:02d} {detail}")
        elif kind in ("done", "failed", "stopped"):
            in_flight.pop(worker_id, None)
            record(kind, index, detail)
        elif kind == "worker_error":
            alive.discard(worker_id)
            worker_errors.append(detail)
            _log(f"worker {worker_id} could not start: {detail}")
            stop.set()
        elif kind == "exit":
            alive.discard(worker_id)

    try:
        for process in processes:
            process.start()
        while alive:
            try:
                handle(events.get(timeout=1))
                continue
            except queue.Empty:
                pass
            dead = [worker_id for worker_id in alive if not processes[worker_id].is_alive()]
            if not dead:
                continue
            # Drain events a worker sent just before it exited.
            while True:
                try:
                    handle(events.get(timeout=0.2))
                except queue.Empty:
                    break
            for worker_id in dead:
                if worker_id in alive:
                    alive.discard(worker_id)
                    index = in_flight.pop(worker_id, None)
                    message = f"worker process exited with code {processes[worker_id].exitcode}"
                    _log(f"worker {worker_id}: {message}")
                    if index is not None:
                        record("failed", index, message)
    finally:
        stop.set()
        for process in processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if worker_errors:
        raise RuntimeError(f"a search worker could not start: {worker_errors[0]}")


__all__ = ["AgentDojoWorkerFactory", "DEFAULT_BATCH_SIZE", "backend_from_config", "run_paper80_search"]
