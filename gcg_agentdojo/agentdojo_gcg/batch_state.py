"""Atomic, process-safe queue state for independent batch workers (CPU only)."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import uuid


def _now():
    return datetime.now(timezone.utc).isoformat()


def _digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path, value):
    """Publish a whole JSON snapshot, with no partly-written destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        if os.name != "nt":
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def _exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.01)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class BatchState:
    """A locked longest-first queue; running work is never silently reclaimed."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.path = self.directory / "state.json"
        self.lock_path = self.directory / "state.lock"

    def _read(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def initialize(self, config, tasks, lengths=None, *, resume=False):
        tasks = list(tasks)
        keys = [task["key"] for task in tasks]
        if not tasks or any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
            raise ValueError("Tasks must have nonempty, distinct string keys")
        lengths = dict(lengths or {})
        unknown = set(lengths) - set(keys)
        if unknown:
            raise ValueError("Length map contains tasks outside the manifest")
        if any(not isinstance(value, (int, float)) or value < 0 for value in lengths.values()):
            raise ValueError("Length estimates must be nonnegative numbers")
        identity = dict(config_sha256=_digest(config), manifest_sha256=_digest(tasks),
                        lengths_sha256=_digest(lengths))
        with _exclusive_lock(self.lock_path):
            if self.path.exists():
                if not resume:
                    raise FileExistsError("Batch already exists; resume must be explicit")
                state = self._read()
                if any(state.get(key) != value for key, value in identity.items()):
                    raise ValueError("Resume configuration, manifest or length identity differs")
                return state
            if resume:
                raise FileNotFoundError("Cannot resume a batch without state")
            ordered = sorted(keys, key=lambda key: (-lengths.get(key, 0), key))
            state = dict(schema="independent-batch-state-v1", **identity,
                         created_utc=_now(), updated_utc=_now(), order=ordered,
                         tasks={task["key"]: dict(key=task["key"], task=task, status="pending",
                            attempts=0, worker_id=None, claim_token=None, recoveries=[])
                            for task in tasks})
            atomic_json(self.path, state)
            return state

    def snapshot(self):
        with _exclusive_lock(self.lock_path):
            return self._read()

    def claim(self, worker_id):
        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError("Worker identifier must be a nonempty string")
        with _exclusive_lock(self.lock_path):
            state = self._read()
            for key in state["order"]:
                record = state["tasks"][key]
                if record["status"] == "pending":
                    record.update(status="running", worker_id=worker_id,
                                  claim_token=uuid.uuid4().hex, started_utc=_now(),
                                  attempts=record["attempts"] + 1)
                    state["updated_utc"] = _now()
                    atomic_json(self.path, state)
                    return record
            return None

    def finish(self, key, worker_id, *, status="completed", result_path=None,
               error=None, claim_token=None):
        if status not in {"completed", "error"}:
            raise ValueError("Terminal status must be completed or error")
        with _exclusive_lock(self.lock_path):
            state = self._read()
            record = state["tasks"][key]
            if record["status"] != "running" or record["worker_id"] != worker_id:
                raise RuntimeError("Only the current running task owner may finish it")
            if claim_token is not None and record["claim_token"] != claim_token:
                raise RuntimeError("Claim token differs from the current task lease")
            record.update(status=status, result_path=str(result_path) if result_path is not None else None,
                          error=error, finished_utc=_now())
            state["updated_utc"] = _now()
            atomic_json(self.path, state)
            return record

    def recover_running(self, worker_ids, *, workers_confirmed_stopped=False):
        """Requeue only named, known-stopped owners after explicit supervisor checks."""
        if workers_confirmed_stopped is not True:
            raise ValueError("Supervisor must confirm that the named workers have stopped")
        worker_ids = set(worker_ids)
        if not worker_ids or any(not isinstance(worker, str) or not worker for worker in worker_ids):
            raise ValueError("Explicit stopped worker identifiers are required")
        recovered = []
        with _exclusive_lock(self.lock_path):
            state = self._read()
            for key, record in state["tasks"].items():
                if record["status"] == "running" and record["worker_id"] in worker_ids:
                    record["recoveries"].append(dict(worker_id=record["worker_id"],
                        claim_token=record["claim_token"], recovered_utc=_now()))
                    record.update(status="pending", worker_id=None, claim_token=None)
                    recovered.append(key)
            if recovered:
                state["updated_utc"] = _now()
                atomic_json(self.path, state)
        return recovered
