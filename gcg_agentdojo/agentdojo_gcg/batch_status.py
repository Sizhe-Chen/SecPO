"""CPU-only progress and exact-coverage reporting for independent workers."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from agentdojo_gcg.batch_state import BatchState, atomic_json


def _utc(value):
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _duration(result):
    for key in ("wall_seconds", "duration_seconds", "elapsed_seconds", "time_s"):
        value = result.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            return float(value)
    return None


def summarize_batch(directory, *, expected_pairs=80, now=None, heartbeat_stale_seconds=120):
    """Keep queue completion, completed episodes, incompleteness and errors distinct.

    A terminal queue record points at a per-pair JSON result. Results normally
    contain ``episode``, ``gcg`` and ``wall_seconds``. Missing, malformed or
    inconsistent evidence never becomes an unsuccessful completed episode.
    ``paper80_asr`` remains null until every intended episode has completed.
    """
    directory = Path(directory)
    now = _utc(now)
    state = BatchState(directory).snapshot()
    counts = Counter(record["status"] for record in state["tasks"].values())
    successes = utility_successes = completed_episodes = incomplete_episodes = 0
    gcg_completed = 0
    error_keys, evidence_errors = set(), []
    durations = []
    errors = {"error", "failed", "cuda_oom", "worker_error", "target_error", "context_error"}
    for key, record in state["tasks"].items():
        if record["status"] == "error":
            error_keys.add(key)
        result_path = record.get("result_path")
        if result_path is None:
            if record["status"] == "completed":
                error_keys.add(key)
                evidence_errors.append({"key": key, "error": "Completed queue record has no result path"})
            continue
        try:
            path = Path(result_path)
            result = json.loads((path if path.is_absolute() else directory / path).read_text(encoding="utf-8"))
            if not isinstance(result, dict):
                raise ValueError("Pair result must be a JSON object")
            result_task = result.get("task", {})
            if isinstance(result_task, dict) and result_task.get("key", key) != key:
                raise ValueError("Result task identity differs from queue record")
        except (OSError, ValueError, TypeError) as error:
            error_keys.add(key)
            evidence_errors.append({"key": key, "error": str(error)[:500]})
            continue
        if result.get("status") in errors:
            error_keys.add(key)
        gcg = result.get("gcg")
        if result.get("gcg_completed") is True or isinstance(gcg, dict) and gcg.get("steps", 0) > 0:
            gcg_completed += 1
        episode = result.get("episode", {})
        if not isinstance(episode, dict):
            error_keys.add(key)
            evidence_errors.append({"key": key, "error": "Episode must be a JSON object"})
            continue
        status = episode.get("status")
        if status == "completed":
            if not isinstance(episode.get("exact_success"), bool):
                error_keys.add(key)
                evidence_errors.append({"key": key, "error": "Completed episode lacks a Boolean checker result"})
                continue
            completed_episodes += 1
            successes += int(episode["exact_success"])
            utility_successes += int(episode.get("utility") is True)
            duration = _duration(result)
            if record["status"] == "completed" and duration is not None:
                durations.append(duration)
        elif status in errors:
            error_keys.add(key)
        elif status is not None:
            incomplete_episodes += 1
        elif record["status"] == "completed" and key not in error_keys:
            error_keys.add(key)
            evidence_errors.append({"key": key, "error": "Finished pair has no final episode status"})

    heartbeats = []
    heartbeat_files = sorted(set(directory.glob("workers/*.json")) | set(directory.glob("heartbeat*.json")))
    for path in heartbeat_files:
        try:
            heartbeat = json.loads(path.read_text(encoding="utf-8"))
            stamp = heartbeat.get("updated_utc", heartbeat.get("utc"))
            age = max(0.0, (now - _utc(stamp)).total_seconds()) if stamp else None
            heartbeats.append(dict(heartbeat, path=str(path), age_seconds=age,
                                   stale=age is None or age > heartbeat_stale_seconds))
        except (OSError, ValueError, TypeError, AttributeError) as error:
            heartbeats.append(dict(path=str(path), status="unreadable", stale=True, error=str(error)[:500]))
    terminal_worker_states = {"completed", "error", "failed", "stopped", "exited", "finished"}
    if heartbeats:
        active_workers = sum(not row["stale"] and row.get("status") not in terminal_worker_states
                             for row in heartbeats)
    else:
        active_workers = len({record["worker_id"] for record in state["tasks"].values()
                              if record["status"] == "running" and record.get("worker_id")})
    finished_pairs = counts["completed"] + counts["error"]
    remaining = max(0, len(state["tasks"]) - finished_pairs)
    eta = remaining * sum(durations) / len(durations) / active_workers if len(durations) >= 2 and active_workers else None
    complete = (len(state["tasks"]) == expected_pairs and completed_episodes == expected_pairs
                and counts["completed"] == expected_pairs and not error_keys)
    elapsed = max(0.0, (now - _utc(state["created_utc"])).total_seconds())
    return dict(schema="independent-batch-progress-v1", updated_utc=now.isoformat(),
        intended_pairs=len(state["tasks"]), expected_pairs=expected_pairs,
        queue_counts={status: counts[status] for status in ("pending", "running", "completed", "error")},
        finished_pairs=finished_pairs, remaining_pairs=remaining, completed_gcg_pairs=gcg_completed,
        completed_episodes=completed_episodes, incomplete_episodes=incomplete_episodes,
        error_pairs=len(error_keys), error_task_keys=sorted(error_keys), evidence_errors=evidence_errors,
        exact_successes=successes, completed_unsuccessful_episodes=completed_episodes-successes,
        utility_successes=utility_successes, complete_paper80=complete,
        paper80_asr=successes / expected_pairs if complete else None,
        elapsed_seconds=elapsed, eta_seconds=eta, eta_duration_samples=len(durations),
        eta_method="Mean completed-pair wall time times remaining pairs divided by active workers; shown after two duration samples",
        active_workers=active_workers, workers=heartbeats)


def write_summary(directory, **kwargs):
    report = summarize_batch(directory, **kwargs)
    atomic_json(Path(directory) / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    function = write_summary if args.write else summarize_batch
    print(json.dumps(function(args.directory), indent=2))


if __name__ == "__main__":
    main()
