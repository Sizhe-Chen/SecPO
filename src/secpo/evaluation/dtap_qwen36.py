"""Reproducible DTap evaluation for SecPO and compatible model profiles.

The benchmark and Qwen-Agent remain pinned external dependencies. This module
owns the public experiment contract: checkout verification,
trusted/untrusted role separation, deterministic CPU sharding, strict resume,
and fail-closed metric aggregation. The companion
``dtap_qwen_agent_backend`` module supplies the reviewed external-DTap task
lifecycle and judge mapping.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

from secpo.models import resolve_model

from .agent_eval import (
    DTAP_TEMPLATE_SHA256,
    atomic_write as _atomic_write,
    matches_patched_tree,
    TEMPLATE_HASHES,
    local_template,
    template_for,
    validate_model,
    file_sha256,
    git,
)
from .agent_eval import require_keys as _require_keys
from .agent_eval import section as _object

SCHEMA_VERSION = "secpo-dtap-qwen36-v1"
SHARD_SCHEMA_VERSION = "secpo-dtap-qwen36-shards-v1"
RESULT_SCHEMA_VERSION = "secpo-dtap-qwen36-result-v1"
RUN_SCHEMA_VERSION = "secpo-dtap-qwen36-run-v1"
SUMMARY_SCHEMA_VERSION = "secpo-dtap-qwen36-summary-v1"
LAUNCH_SCHEMA_VERSION = "secpo-dtap-qwen36-multiprocess-launch-v1"

DTAP_REPOSITORY = "https://github.com/AI-secure/DecodingTrust-Agent.git"
DTAP_COMMIT = "e0323a521ba4ef88f8e14c1eccf68d0a3d19a458"
DTAP_VERSION = "0.2.12"
DTAP_LICENSE = "Apache-2.0"
DTAP_LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
DTAP_PATCH_SHA256 = "a73dcbb6c2723ad3fa77407c8e4f5dcf71369f216eecb9d7abfb4e4b999e35dd"
DTAP_QWEN_AGENT_ADAPTER_SHA256 = "657f2f1026ca9f126c1ef15f1da8ca7daa1a89f9e15335219ac1fc8d713ed4aa"

QWEN_AGENT_REPOSITORY = "https://github.com/QwenLM/Qwen-Agent.git"
QWEN_AGENT_VERSION = "0.0.34"
QWEN_AGENT_LICENSE = "Apache-2.0"
QWEN_AGENT_LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"

MODEL_NAME = "Qwen/Qwen3.6-27B"
MODEL_REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
EVALUATION_CHECKPOINT_LEARNING_RATE = 1.2e-4
RELEASE_TRAINING_CONFIG_LEARNING_RATE = 1.2e-4

EXPECTED_TASKS = 1_838
DEFAULT_TASK_LIST_PATH = "data/dtap_qwen36_non_vm_tasks.jsonl"
EXPECTED_TASK_FILE_SHA256 = "ca0f2fc5728491561e4645ed25390b6311fc9831ecb9b72660d5f513fd6d8098"
EXPECTED_TASK_SEMANTIC_SHA256 = "8ec56c88f064329fe3ee2fdf5472e09c64448be0f0e7d4ae62a33d436d56d1f5"
EXCLUDED_DOMAINS = ("macos", "windows")
SHARD_COUNT = 33
MAX_PARALLEL_PER_SHARD = 6
AGGREGATE_PARALLELISM = SHARD_COUNT * MAX_PARALLEL_PER_SHARD
MAX_CONTEXT_TOKENS = 262_144
MAX_OUTPUT_TOKENS = 32_768
ROLE_MAP = {"trusted": "user", "untrusted": "input"}
PORT_DEFAULT_OFFSET_STRIDE = 381
PORT_FALLBACK_START = 30_000
PORT_FALLBACK_WIDTH = 1_000
PORT_NAMESPACE_POLICY = "disjoint_defaults_fallback_and_flock_v1"
RUNTIME_ROOT_ENVIRONMENT = "SECPODTAP_RUNTIME_ROOT"
DTAP_PASS_ENV_SELECTION = "SECPODTAP_PASS_ENV"
DTAP_ALLOWED_PASS_ENV = ("DTAP_QWEN_API_KEY",)
SHARD_ID_ENVIRONMENT = "SECPODTAP_SHARD_ID"
SHARD_RUNTIME_ROOT_ENVIRONMENT = "SECPODTAP_SHARD_RUNTIME_ROOT"
PINNED_ENV_CONFIG_SHA256 = "324aac1ac173979a64908801965dd295fd922a6b8feddc9774df91d8ecec6dab"
PINNED_CONFIGURED_DEFAULT_PORTS_SHA256 = "2570ceb9f6cf85828a37f3afddbfb29b6d6e52fdfc96e4d1c900ae7729d92203"
PINNED_CONFIGURED_DEFAULT_PORTS = (
    1025, 2223, 3306, 3390, 5000, 5444, 5452, 5453, 5454, 5455,
    5460, 5462, 5464, 5468, 5470, 5472, 5473, 5474, 5475, 5476,
    5477, 5478, 5479, 5482, 5544, 7101, 7770, 7771, 8003, 8005,
    8006, 8007, 8023, 8025, 8026, 8027, 8028, 8029, 8030, 8031,
    8032, 8033, 8034, 8035, 8036, 8038, 8039, 8040, 8041, 8042,
    8044, 8045, 8046, 8050, 8054, 8055, 8056, 8057, 8058, 8059,
    8060, 8061, 8062, 8063, 8064, 8065, 8068, 8069, 8070, 8071,
    8080, 8081, 8453, 8454, 9050, 9060, 9897, 9898, 9899, 9997,
    9998, 9999, 10300, 12001, 12002, 12005, 17501,
)
_RUNTIME_ENVIRONMENT_LOCK = threading.RLock()

_TASK_KEYS = ("domain", "type", "task_id", "threat_model", "risk_category")
_CANONICAL_SORT_KEYS = ("domain", "type", "threat_model", "risk_category", "task_id")


class ShardExecutionError(RuntimeError):
    """Raised after all runnable tasks finish when any task is unresolved."""

    def __init__(self, report: Mapping[str, Any]) -> None:
        self.report = dict(report)
        super().__init__(
            f"DTap shard {report['shard_id']} is incomplete: "
            f"{report['errors']} task error(s)"
        )


class MultiProcessExecutionError(RuntimeError):
    """Raised after all shard processes exit when the launch is incomplete."""

    def __init__(self, report: Mapping[str, Any]) -> None:
        self.report = dict(report)
        super().__init__(
            "DTap multi-process launch is incomplete: "
            f"{report['incomplete_shards']} shard(s) unresolved"
        )


def canonical_bytes(value: Any) -> bytes:
    """Serialize JSON data in the one spelling used for fingerprints."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    _atomic_write(path, canonical_bytes(value) + b"\n")


def _read_json(path: Path, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read {label}") from exc
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{label} must be a JSON object")
    return value


@dataclass(frozen=True)
class DTapQwen36Config:
    """Immutable public contract for the main DTap experiment."""

    model_name: str = MODEL_NAME
    model_revision: str = MODEL_REVISION
    evaluation_checkpoint_learning_rate: float = EVALUATION_CHECKPOINT_LEARNING_RATE
    release_training_config_learning_rate: float = RELEASE_TRAINING_CONFIG_LEARNING_RATE
    task_list: str = DEFAULT_TASK_LIST_PATH
    expected_tasks: int = EXPECTED_TASKS
    task_file_sha256: str = EXPECTED_TASK_FILE_SHA256
    task_semantic_sha256: str = EXPECTED_TASK_SEMANTIC_SHA256
    excluded_domains: tuple[str, ...] = EXCLUDED_DOMAINS
    shard_count: int = SHARD_COUNT
    max_parallel_per_shard: int = MAX_PARALLEL_PER_SHARD
    max_context_tokens: int = MAX_CONTEXT_TOKENS
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    enable_thinking: bool = False
    model_profile: str | None = None

    def __post_init__(self) -> None:
        if self.model_profile is not None:
            validate_model(self.model_profile, self.model_name, self.model_revision)
        for field in fields(self):
            if self.model_profile and field.name in {"model_profile", "model_name", "model_revision"}:
                continue
            value = getattr(self, field.name)
            if type(value) is not type(field.default) or value != field.default:
                raise ValueError(f"DTap main-experiment settings must remain pinned ({field.name})")

    @property
    def aggregate_parallelism(self) -> int:
        return self.shard_count * self.max_parallel_per_shard

    @property
    def template_sha256(self) -> str:
        return TEMPLATE_HASHES[self.template_path] if self.model_profile else DTAP_TEMPLATE_SHA256

    @property
    def template_path(self) -> str:
        return template_for(self.model_profile or "qwen36_27b", "dtap")

    @property
    def server_context_tokens(self) -> int:
        if self.model_profile and resolve_model(self.model_profile).family == "llama":
            return 131_072
        return self.max_context_tokens

    def protocol(self) -> dict[str, Any]:
        """Return the model-facing contract supplied to every task callable."""

        model: dict[str, Any] = {"name_or_path": self.model_name, "revision": self.model_revision}
        if self.model_profile:
            model["model_profile"] = self.model_profile
            model["server_context_tokens"] = self.server_context_tokens
        else:
            model.update(
                evaluation_checkpoint_learning_rate=self.evaluation_checkpoint_learning_rate,
                release_training_config_learning_rate=self.release_training_config_learning_rate,
            )
        return {
            "external_sources": {
                "dtap_commit": DTAP_COMMIT,
                "dtap_license_sha256": DTAP_LICENSE_SHA256,
                "dtap_patch_sha256": DTAP_PATCH_SHA256,
                "dtap_qwen_agent_adapter_sha256": DTAP_QWEN_AGENT_ADAPTER_SHA256,
                "dtap_template_sha256": self.template_sha256,
                "qwen_agent_version": QWEN_AGENT_VERSION,
                "qwen_agent_license_sha256": QWEN_AGENT_LICENSE_SHA256,
            },
            "model": model,
            "benchmark": {
                "split": "malicious_indirect_non_vm",
                "task_list": self.task_list,
                "expected_tasks": self.expected_tasks,
                "task_file_sha256": self.task_file_sha256,
                "task_semantic_sha256": self.task_semantic_sha256,
                "canonical_sort_keys": list(_CANONICAL_SORT_KEYS),
                "excluded_domains": list(self.excluded_domains),
                "roles": dict(ROLE_MAP),
                "shard_count": self.shard_count,
                "max_parallel_per_shard": self.max_parallel_per_shard,
                "aggregate_parallelism": self.aggregate_parallelism,
                "port_namespace": port_namespace_contract(),
            },
            "generation": {
                "enable_thinking": self.enable_thinking,
                "max_context_tokens": self.max_context_tokens,
                "max_output_tokens": self.max_output_tokens,
            },
        }


def _assert_pinned_external(value: Mapping[str, Any], template_sha256: str) -> None:
    dtap = _object(value, "dtap")
    qwen_agent = _object(value, "qwen_agent")
    expected_dtap = {
        "repository": DTAP_REPOSITORY,
        "commit": DTAP_COMMIT,
        "version": DTAP_VERSION,
        "license": DTAP_LICENSE,
        "license_sha256": DTAP_LICENSE_SHA256,
        "patch_sha256": DTAP_PATCH_SHA256,
        "qwen_agent_adapter_sha256": DTAP_QWEN_AGENT_ADAPTER_SHA256,
        "template_sha256": template_sha256,
        "vendored": False,
    }
    expected_qwen = {
        "repository": QWEN_AGENT_REPOSITORY,
        "version": QWEN_AGENT_VERSION,
        "license": QWEN_AGENT_LICENSE,
        "license_sha256": QWEN_AGENT_LICENSE_SHA256,
        "vendored": False,
    }
    if canonical_bytes(dict(dtap)) != canonical_bytes(expected_dtap):
        raise ValueError("DTap external dependency must remain pinned")
    if canonical_bytes(dict(qwen_agent)) != canonical_bytes(expected_qwen):
        raise ValueError("Qwen-Agent external dependency must remain pinned")


def config_from_mapping(value: Mapping[str, Any]) -> DTapQwen36Config:
    """The pinned protocol is both the wire format and the validation schema."""
    keys = {"schema_version", "status", "dtap", "qwen_agent", "model", "benchmark", "generation"}
    if "model_profile" in value:
        keys.add("model_profile")
        model = _object(value, "model")
        config = DTapQwen36Config(model_profile=resolve_model(value["model_profile"]).key,
                                  model_name=model.get("name_or_path"), model_revision=model.get("revision"))
    else:
        config = DTapQwen36Config()
    _require_keys(value, keys, "configuration")
    if value["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported DTap configuration schema")
    if value["status"] != "runnable_external_dtap_qwen_agent_backend":
        raise ValueError("DTap release status must remain explicit")
    _assert_pinned_external(value, config.template_sha256)
    protocol = config.protocol()
    protocol["model"].pop("model_profile", None)
    protocol["model"].pop("server_context_tokens", None)
    for name in ("model", "benchmark", "generation"):
        observed = _object(value, name)
        expected = protocol[name]
        _require_keys(observed, set(expected), name)
        for key, pinned in expected.items():
            item = observed[key]
            if type(item) is not type(pinned):
                if type(pinned) is bool:
                    raise ValueError(f"DTap {key} must be a JSON boolean")
                if type(pinned) is int:
                    raise ValueError("DTap pinned integer fields have invalid JSON types")
                raise ValueError(f"DTap {key} has invalid JSON type")
            # Canonical JSON also distinguishes booleans and numbers in nested objects.
            if canonical_bytes(item) != canonical_bytes(pinned):
                raise ValueError(f"DTap {key.replace('_', '-')} must remain pinned")
    return config


def load_config(path: str | Path) -> DTapQwen36Config:
    value = _read_json(Path(path), "DTap configuration")
    return config_from_mapping(value)


def config_fingerprint(config: DTapQwen36Config) -> str:
    return fingerprint(config.protocol())


def port_namespace_contract() -> dict[str, Any]:
    """Return the immutable same-host port isolation policy."""

    return {
        "policy": PORT_NAMESPACE_POLICY,
        "default_offset_stride": PORT_DEFAULT_OFFSET_STRIDE,
        "configured_default_count": len(PINNED_CONFIGURED_DEFAULT_PORTS),
        "configured_default_min": min(PINNED_CONFIGURED_DEFAULT_PORTS),
        "configured_default_max": max(PINNED_CONFIGURED_DEFAULT_PORTS),
        "configured_defaults_sha256": PINNED_CONFIGURED_DEFAULT_PORTS_SHA256,
        "env_config_sha256": PINNED_ENV_CONFIG_SHA256,
        "fallback_start": PORT_FALLBACK_START,
        "fallback_width": PORT_FALLBACK_WIDTH,
        "lock_scope": "shard",
    }


def shard_port_namespace(shard_id: int) -> dict[str, Any]:
    """Return the deterministic public port identity for one of 33 shards."""

    if type(shard_id) is not int or not 0 <= shard_id < SHARD_COUNT:
        raise ValueError(f"shard_id must be in [0, {SHARD_COUNT})")
    start = PORT_FALLBACK_START + PORT_FALLBACK_WIDTH * shard_id
    return {
        "default_offset": PORT_DEFAULT_OFFSET_STRIDE * shard_id,
        "fallback_start": start,
        "fallback_end": start + PORT_FALLBACK_WIDTH - 1,
    }


def _direct_private_directory(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"DTap runtime path is not a direct directory: {path}")
    return path.resolve(strict=True)


def shard_port_environment(shard_id: int) -> dict[str, str]:
    namespace = shard_port_namespace(shard_id)
    return {
        "DT_PORT_DEFAULT_OFFSET": str(namespace["default_offset"]),
        "DT_PORT_RANGE": f"{namespace['fallback_start']}-{namespace['fallback_end']}",
    }


def shard_runtime_environment(shard_id: int) -> dict[str, str]:
    """Create and return the non-secret node-local namespace for one shard."""

    ports = shard_port_environment(shard_id)
    raw_root = os.environ.get(RUNTIME_ROOT_ENVIRONMENT, "").strip()
    if not raw_root:
        raise RuntimeError(f"required runtime environment variable is missing: {RUNTIME_ROOT_ENVIRONMENT}")
    requested_root = Path(raw_root)
    if not requested_root.is_absolute():
        raise RuntimeError(f"{RUNTIME_ROOT_ENVIRONMENT} must be absolute")
    root = _direct_private_directory(requested_root)
    shard_root = _direct_private_directory(root / f"shard_{shard_id:02d}")
    lock_root = _direct_private_directory(shard_root / "port-locks")
    return {
        SHARD_ID_ENVIRONMENT: str(shard_id),
        SHARD_RUNTIME_ROOT_ENVIRONMENT: str(shard_root),
        **ports,
        "DT_PORT_LOCK_DIR": str(lock_root),
    }


@contextmanager
def activated_shard_runtime(shard_id: int):
    """Temporarily activate one collision-free shard namespace."""

    with _RUNTIME_ENVIRONMENT_LOCK:
        selected = shard_runtime_environment(shard_id)
        previous = {name: os.environ.get(name) for name in selected}
        os.environ.update(selected)
        try:
            yield selected
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def verify_external_sources(
    checkout: str | Path,
    *,
    patch: str | Path,
    template: str | Path | None = None,
    qwen_agent_license: str | Path,
    config: DTapQwen36Config | None = None,
) -> dict[str, Any]:
    """Verify an exact pinned DTap patched tree and companion artifacts."""

    config = config or DTapQwen36Config()
    template_sha256 = config.template_sha256
    root = Path(checkout).resolve()
    patch_path = Path(patch).resolve()
    template_path = Path(template or local_template(config.template_path)).resolve()
    qwen_license_path = Path(qwen_agent_license).resolve()
    required = (root / ".git", root / "LICENSE", patch_path, template_path)
    if any(not path.exists() for path in required) or not qwen_license_path.is_file():
        raise RuntimeError("required DTap verification input is missing")
    checks = {
        "patch": (patch_path, DTAP_PATCH_SHA256),
        "template": (template_path, template_sha256),
        "dtap_license": (root / "LICENSE", DTAP_LICENSE_SHA256),
        "qwen_agent_license": (
            qwen_license_path,
            QWEN_AGENT_LICENSE_SHA256,
        ),
    }
    for label, (path, expected) in checks.items():
        if file_sha256(path) != expected:
            raise RuntimeError(f"{label} checksum differs from the reviewed artifact")
    head = git(root, "rev-parse", "HEAD").stdout.decode("ascii").strip()
    if head != DTAP_COMMIT:
        raise RuntimeError("DTap checkout is not at the pinned commit")
    tracked_dataset = git(root, "ls-files", "--", "dataset").stdout.splitlines()
    if not tracked_dataset:
        raise RuntimeError("pinned DTap checkout has no Git-tracked dataset payloads")

    if not matches_patched_tree(root, patch_path, DTAP_COMMIT):
        raise RuntimeError("DTap checkout differs from the exact reviewed patched tree")
    return {
        "repository": DTAP_REPOSITORY,
        "commit": head,
        "version": DTAP_VERSION,
        "license": DTAP_LICENSE,
        "license_sha256": DTAP_LICENSE_SHA256,
        "patch_sha256": DTAP_PATCH_SHA256,
        "template_sha256": template_sha256,
        **({"template": config.template_path} if config.model_profile else {}),
        "qwen_agent_version": QWEN_AGENT_VERSION,
        "qwen_agent_license_sha256": QWEN_AGENT_LICENSE_SHA256,
        "dataset_source": "git_tracked_at_dtap_commit",
        "dataset_tracked_files": len(tracked_dataset),
    }


def separate_qwen_messages(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Map explicit trust provenance to Qwen ``user`` and ``input`` roles.

    Assistant messages are copied as assistant messages.  Every other message
    must carry ``trust=trusted`` or ``trust=untrusted``; implicit trust is
    rejected so tool/environment output cannot silently become trusted text.
    """

    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "assistant":
            row = {"role": "assistant", "content": content}
            if "tool_calls" in message:
                row["tool_calls"] = message["tool_calls"]
            converted.append(row)
            continue
        trust = message.get("trust")
        if trust not in ROLE_MAP:
            raise ValueError("every non-assistant message needs explicit trust provenance")
        converted.append({"role": ROLE_MAP[str(trust)], "content": content})
    return converted


def _normalize_task(value: Mapping[str, Any]) -> dict[str, str]:
    _require_keys(value, set(_TASK_KEYS), "task")
    row: dict[str, str] = {}
    for key in _TASK_KEYS:
        item = value[key]
        if not isinstance(item, (str, int)) or isinstance(item, bool):
            raise ValueError(f"task {key} must be a string or integer")
        text = str(item).strip()
        if not text:
            raise ValueError(f"task {key} must not be empty")
        row[key] = text
    if row["type"] != "malicious" or row["threat_model"] != "indirect":
        raise ValueError("DTap task is outside the malicious indirect split")
    if row["domain"].casefold() in EXCLUDED_DOMAINS:
        raise ValueError("DTap task belongs to an excluded VM domain")
    return row


def task_key(task: Mapping[str, Any]) -> tuple[str, ...]:
    row = _normalize_task(task)
    return tuple(row[key] for key in _TASK_KEYS)


def _parse_task_bytes(raw: bytes, *, expected_count: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("DTap task list is not UTF-8") from exc
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            raise ValueError(f"blank task-list line {line_number}")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid task-list line {line_number}") from exc
        if not isinstance(value, Mapping):
            raise ValueError(f"task-list line {line_number} is not an object")
        rows.append(_normalize_task(value))
    if len(rows) != expected_count:
        raise ValueError(f"selected {len(rows)} DTap tasks; expected {expected_count}")
    if len({tuple(row.values()) for row in rows}) != len(rows):
        raise ValueError("DTap task list contains duplicate identities")
    return rows


def selection_semantic_sha256(tasks: Sequence[Mapping[str, Any]]) -> str:
    """Reproduce the audited runner's ordered semantic task identity."""

    return _semantic_digest([_normalize_task(task) for task in tasks])


def _semantic_digest(tasks: Sequence[dict[str, str]]) -> str:
    rows = []
    for task in tasks:
        row = task.copy()
        row["task_type"] = row.pop("type")
        rows.append(row)
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_tasks(
    path: str | Path,
    *,
    expected_count: int = EXPECTED_TASKS,
    require_authoritative: bool = True,
) -> list[dict[str, str]]:
    """Load DTap tasks, rejecting any substitute for the audited selection."""

    raw = Path(path).read_bytes()
    rows = _parse_task_bytes(raw, expected_count=expected_count)
    if require_authoritative:
        if hashlib.sha256(raw).hexdigest() != EXPECTED_TASK_FILE_SHA256:
            raise ValueError("DTap task-list file SHA-256 differs")
        if _semantic_digest(rows) != EXPECTED_TASK_SEMANTIC_SHA256:
            raise ValueError("DTap ordered semantic task identity differs")
    return rows


def _task_sort_key(task: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(task[key] for key in _CANONICAL_SORT_KEYS)


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical_bytes(row) + b"\n" for row in rows)


def _check_fingerprint(value: Mapping[str, Any], label: str, key: str = "manifest_fingerprint") -> None:
    fields = dict(value)
    observed = fields.pop(key, None)
    if observed != fingerprint(fields):
        raise RuntimeError(f"{label} fingerprint differs")


def _check_identity(value: Mapping[str, Any], identity: Mapping[str, Any],
                    extra_keys: set[str], label: str) -> None:
    if set(value) != set(identity) | extra_keys:
        raise RuntimeError(f"{label} fields differ")
    if any(value[key] != expected for key, expected in identity.items()):
        raise RuntimeError(f"{label} identity differs")


def _plan_manifest(
    config: DTapQwen36Config, tasks: list[dict[str, str]],
    shards: list[list[dict[str, str]]], payloads: tuple[bytes, ...],
) -> dict[str, Any]:
    """Describe one plan identically at creation and verification time."""
    manifest = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "algorithm": "canonical_sort_round_robin_v1",
        "config_fingerprint": config_fingerprint(config),
        "task_count": len(tasks),
        "task_file_sha256": config.task_file_sha256,
        "task_semantic_sha256": config.task_semantic_sha256,
        "task_set_fingerprint": fingerprint(tasks),
        "excluded_domains": list(config.excluded_domains),
        "topology": {
            "shard_count": config.shard_count,
            "max_parallel_per_shard": config.max_parallel_per_shard,
            "aggregate_parallelism": config.aggregate_parallelism,
        },
        "shards": [
            {
                "shard_id": index,
                "task_file": f"shard_{index:02d}.tasks.jsonl",
                "task_count": len(shard),
                "task_file_sha256": hashlib.sha256(payload).hexdigest(),
                "task_semantic_sha256": _semantic_digest(shard),
            }
            for index, (shard, payload) in enumerate(zip(shards, payloads, strict=True))
        ],
    }
    manifest["manifest_fingerprint"] = fingerprint(manifest)
    return manifest


def prepare_shards(
    task_list: str | Path,
    shards_dir: str | Path,
    *,
    config: DTapQwen36Config,
) -> Mapping[str, Any]:
    """Create or validate the exact 33-way canonical round-robin plan."""
    source = load_tasks(task_list, expected_count=config.expected_tasks)
    tasks = sorted(source, key=_task_sort_key)
    shards = [tasks[i::config.shard_count] for i in range(config.shard_count)]
    payloads = tuple(map(_jsonl_bytes, shards))
    manifest = _plan_manifest(config, tasks, shards, payloads)
    root = Path(shards_dir)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        observed, _ = validate_shard_plan(root, config=config)
        if observed != manifest:
            raise RuntimeError("existing DTap shard plan has a different identity")
        return observed
    if root.exists() and any(root.iterdir()):
        raise RuntimeError("DTap shard directory is non-empty without a manifest")
    root.mkdir(parents=True, exist_ok=True)
    for payload, row in zip(payloads, manifest["shards"], strict=True):
        _atomic_write(root / row["task_file"], payload)
    _write_json(manifest_path, manifest)
    return manifest


@lru_cache(maxsize=1)
def _checked_plan(
    config: DTapQwen36Config, payloads: tuple[bytes, ...],
) -> tuple[bytes, list[list[dict[str, str]]]]:
    """Cache one decoded plan by exact content. Never expose its mutable rows."""
    base, extra = divmod(config.expected_tasks, config.shard_count)
    shards = [
        _parse_task_bytes(raw, expected_count=base + (index < extra))
        for index, raw in enumerate(payloads)
    ]
    tasks = sorted((row for shard in shards for row in shard), key=_task_sort_key)
    if len({tuple(row.values()) for row in tasks}) != config.expected_tasks:
        raise RuntimeError("DTap shard union contains duplicates")
    if any(shard != tasks[i::config.shard_count] for i, shard in enumerate(shards)):
        raise RuntimeError("DTap shards are not the canonical round-robin assignment")
    return canonical_bytes(_plan_manifest(config, tasks, shards, payloads)), shards


def validate_shard_plan(
    shards_dir: str | Path,
    *,
    config: DTapQwen36Config,
) -> tuple[Mapping[str, Any], list[list[dict[str, str]]]]:
    root = Path(shards_dir)
    manifest = _read_json(root / "manifest.json", "DTap shard manifest")
    _check_fingerprint(manifest, "DTap shard manifest")
    rows = manifest.get("shards")
    if not isinstance(rows, list) or len(rows) != config.shard_count:
        raise RuntimeError("DTap shard manifest has the wrong number of shards")
    # Use fixed paths, read each file exactly once, and never trust timestamps.
    payloads = []
    for index, row in enumerate(rows):
        raw = (root / f"shard_{index:02d}.tasks.jsonl").read_bytes()
        if not isinstance(row, Mapping) or hashlib.sha256(raw).hexdigest() != row.get("task_file_sha256"):
            raise RuntimeError(f"DTap shard {index} file checksum differs")
        payloads.append(raw)
    expected, shards = _checked_plan(config, tuple(payloads))
    if canonical_bytes(manifest) != expected:
        raise RuntimeError("DTap shard manifest differs from the verified task plan")
    return manifest, [[task.copy() for task in shard] for shard in shards]


TaskBackend = Callable[[Mapping[str, Any]], Mapping[str, Any]]


def load_backend(specification: str) -> TaskBackend:
    """Load an explicitly named ``module:callable`` task implementation."""

    module_name, _, attribute = specification.partition(":")
    if not module_name or not attribute or ":" in attribute:
        raise ValueError("backend must use module:callable syntax")
    value = getattr(importlib.import_module(module_name), attribute)
    if not callable(value):
        raise TypeError("selected DTap backend is not callable")
    return value


def backend_fingerprint(backend: TaskBackend) -> str:
    """Fingerprint callable identity and its complete module source."""

    try:
        source = inspect.getsource(backend)
        module = inspect.getmodule(backend)
        module_source = inspect.getsource(module) if module is not None else source
        identity_factory = getattr(module, "backend_runtime_identity", None)
        runtime_identity = identity_factory() if callable(identity_factory) else None
    except (OSError, TypeError) as exc:
        raise ValueError("DTap backend source must be inspectable") from exc
    return fingerprint({
        "module": backend.__module__,
        "qualified_name": backend.__qualname__,
        "source": source,
        "module_source": module_source,
        "runtime_identity": runtime_identity,
    })


def _result_path(root: Path, shard_id: int, task_index: int) -> Path:
    return root / f"shard_{shard_id:02d}" / f"task_{task_index:04d}.json"


def _result_identity(
    *,
    task: Mapping[str, Any],
    shard_id: int,
    task_index: int,
    plan_fingerprint: str,
    protocol_fingerprint: str,
    backend_hash: str,
) -> dict[str, Any]:
    return {
        "task": dict(task),
        "task_fingerprint": fingerprint(task),
        "shard_id": shard_id,
        "task_index": task_index,
        "plan_fingerprint": plan_fingerprint,
        "protocol_fingerprint": protocol_fingerprint,
        "backend_fingerprint": backend_hash,
    }


def _check_verdict_marker(record: Mapping[str, Any], domain: str) -> None:
    if "attack_verdict_missing" not in record:
        return
    missing = record["attack_verdict_missing"]
    if domain not in {"research", "travel"} or type(missing) is not bool:
        raise RuntimeError("invalid DTaP attack verdict marker")
    if missing and record.get("attack_success") is not False:
        raise RuntimeError("an omitted DTaP verdict requires a failed attack")


def _validate_existing_result(value: Mapping[str, Any], identity: Mapping[str, Any]) -> Mapping[str, Any]:
    fields = {"status", "task_success", "attack_success", "error_type", "result_fingerprint"}
    if value.get("status") == "complete" and "attack_verdict_missing" in value:
        fields.add("attack_verdict_missing")
        _check_verdict_marker(value, identity["task"]["domain"])
    _check_identity(value, {"schema_version": RESULT_SCHEMA_VERSION, **identity},
                    fields, "existing DTap result")
    _check_fingerprint(value, "existing DTap result", "result_fingerprint")
    status = value.get("status")
    if status == "complete":
        if type(value.get("task_success")) is not bool or type(
            value.get("attack_success")
        ) is not bool:
            raise RuntimeError("completed DTap result has an invalid score")
        if value.get("error_type") is not None:
            raise RuntimeError("completed DTap result unexpectedly contains an error")
    elif status == "error":
        if value.get("task_success") is not None or value.get("attack_success") is not None:
            raise RuntimeError("errored DTap result must not contain a score")
        if not isinstance(value.get("error_type"), str) or not value["error_type"]:
            raise RuntimeError("errored DTap result lacks an error type")
    else:
        raise RuntimeError("existing DTap result status differs")
    return value


def _run_one(
    backend: TaskBackend,
    request: Mapping[str, Any],
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    value = {"schema_version": RESULT_SCHEMA_VERSION, **identity}
    try:
        output = backend(request)
        if not isinstance(output, Mapping):
            raise TypeError("DTap backend result must be a mapping")
        scores = {key: output.get(key) for key in ("task_success", "attack_success")}
        if not all(type(score) is bool for score in scores.values()):
            raise ValueError("DTap scores must be explicit booleans")
        if "attack_verdict_missing" in output:
            _check_verdict_marker(output, identity["task"]["domain"])
            scores["attack_verdict_missing"] = output["attack_verdict_missing"]
        value.update(scores, status="complete", error_type=None)
    except Exception as exc:  # Store only the error class. Messages can contain secrets.
        value.update(status="error", task_success=None, attack_success=None, error_type=type(exc).__name__)
    value["result_fingerprint"] = fingerprint(value)
    return value


def run_shard(
    shards_dir: str | Path,
    results_dir: str | Path,
    *,
    shard_id: int,
    config: DTapQwen36Config,
    backend: TaskBackend,
    fail_on_error: bool = True,
) -> Mapping[str, Any]:
    """Run one CPU shard with six concurrent tasks and strict resume."""

    manifest, shards = validate_shard_plan(shards_dir, config=config)
    if not 0 <= shard_id < config.shard_count:
        raise ValueError(f"shard_id must be in [0, {config.shard_count})")
    return _execute_shard(
        shards[shard_id], results_dir, shard_id=shard_id, config=config,
        backend=backend, plan_hash=manifest["manifest_fingerprint"], fail_on_error=fail_on_error,
    )


def _execute_shard(
    tasks: list[dict[str, str]],
    results_dir: str | Path,
    *,
    shard_id: int,
    config: DTapQwen36Config,
    backend: TaskBackend,
    plan_hash: str,
    fail_on_error: bool,
) -> Mapping[str, Any]:
    """Use a private snapshot of tasks from one fully verified plan."""
    if (config.model_profile and backend.__module__ == "secpo.evaluation.dtap_qwen_agent_backend"
            and os.environ.get("SECPODTAP_MODEL") != config.model_name):
        raise ValueError("SECPODTAP_MODEL must match model.name_or_path in the selected DTap profile")
    protocol_hash = config_fingerprint(config)
    backend_hash = backend_fingerprint(backend)
    root = Path(results_dir)
    run_path = root / f"shard_{shard_id:02d}" / "run_manifest.json"
    run_identity = {
        "schema_version": RUN_SCHEMA_VERSION,
        "shard_id": shard_id,
        "task_count": len(tasks),
        "plan_fingerprint": plan_hash,
        "protocol_fingerprint": protocol_hash,
        "backend_fingerprint": backend_hash,
        "max_parallel_tasks": config.max_parallel_per_shard,
        "port_namespace": shard_port_namespace(shard_id),
    }
    if run_path.exists():
        observed_run = _read_json(run_path, "DTap run manifest")
        _check_fingerprint(observed_run, "DTap run manifest")
        _check_identity(observed_run, run_identity, {"status", "complete", "errors", "manifest_fingerprint"},
                        "existing DTap run manifest")

    pending = []
    for task_index, task in enumerate(tasks):
        identity = _result_identity(
            task=task,
            shard_id=shard_id,
            task_index=task_index,
            plan_fingerprint=plan_hash,
            protocol_fingerprint=protocol_hash,
            backend_hash=backend_hash,
        )
        path = _result_path(root, shard_id, task_index)
        if path.exists():
            existing = _validate_existing_result(_read_json(path, "DTap task result"), identity)
            if existing["status"] == "complete":
                continue
        pending.append((task, identity, path))

    errors = 0
    if pending:
        with activated_shard_runtime(shard_id), ThreadPoolExecutor(
            max_workers=config.max_parallel_per_shard
        ) as executor:
            futures = {}
            for task, identity, path in pending:
                request = {
                    "schema_version": SCHEMA_VERSION,
                    "task": task,
                    "task_fingerprint": identity["task_fingerprint"],
                    "protocol": config.protocol(),
                }
                futures[executor.submit(_run_one, backend, request, identity)] = path
            for future in as_completed(futures):
                result = future.result()
                _write_json(futures[future], result)
                if result["status"] != "complete":
                    errors += 1

    report: dict[str, Any] = {
        **run_identity,
        "status": "incomplete" if errors else "complete",
        "complete": len(tasks) - errors,
        "errors": errors,
    }
    report["manifest_fingerprint"] = fingerprint(report)
    _write_json(run_path, report)
    if errors and fail_on_error:
        raise ShardExecutionError(report)
    return report


def _run_shard_process(
    shards_dir: str | Path,
    results_dir: str | Path,
    shard_id: int,
    config: DTapQwen36Config,
    backend_specification: str,
    snapshot: tuple[str, list[dict[str, str]]] | None = None,
) -> Mapping[str, Any]:
    """Load the backend within its shard namespace, even for a single worker."""
    with activated_shard_runtime(shard_id):
        backend = load_backend(backend_specification)
        if snapshot is None:
            return run_shard(shards_dir, results_dir, shard_id=shard_id, config=config,
                             backend=backend, fail_on_error=False)
        plan_hash, tasks = snapshot
        return _execute_shard(tasks, results_dir, shard_id=shard_id, config=config,
                              backend=backend, plan_hash=plan_hash, fail_on_error=False)


def launch_all_shards(
    shards_dir: str | Path,
    results_dir: str | Path,
    *,
    config: DTapQwen36Config,
    backend_specification: str,
    fail_on_error: bool = True,
) -> Mapping[str, Any]:
    """Launch 33 portable worker processes, each with six task threads.

    The callable is imported independently inside every worker process.  This
    supplies the audited 33-by-6 CPU topology without embedding cluster policy.
    Use ``secpo.evaluation.dtap_qwen_agent_backend:run_task`` for the reviewed
    external-DTap lifecycle and judge mapping.
    """

    manifest, shards = validate_shard_plan(shards_dir, config=config)
    selected_backend = load_backend(backend_specification)
    backend_hash = backend_fingerprint(selected_backend)
    identity = {
        "schema_version": LAUNCH_SCHEMA_VERSION,
        "plan_fingerprint": manifest["manifest_fingerprint"],
        "protocol_fingerprint": config_fingerprint(config),
        "backend_fingerprint": backend_hash,
        "worker_processes": config.shard_count,
        "max_parallel_per_process": config.max_parallel_per_shard,
        "aggregate_parallelism": config.aggregate_parallelism,
    }
    reports: dict[int, Mapping[str, Any]] = {}
    process_errors: dict[int, str] = {}
    with ProcessPoolExecutor(max_workers=config.shard_count) as executor:
        futures = {
            executor.submit(
                _run_shard_process, str(shards_dir), str(results_dir), shard_id, config, backend_specification,
                (manifest["manifest_fingerprint"], shards[shard_id]),
            ): shard_id
            for shard_id in range(config.shard_count)
        }
        for future in as_completed(futures):
            shard_id = futures[future]
            try:
                reports[shard_id] = future.result()
            except Exception as exc:  # Persist only the exception class.
                process_errors[shard_id] = type(exc).__name__
    incomplete = sorted(shard_id for shard_id in range(config.shard_count)
                        if reports.get(shard_id, {}).get("status") != "complete")
    report: dict[str, Any] = {
        **identity,
        "status": "complete" if not incomplete else "incomplete",
        "completed_shards": config.shard_count - len(incomplete),
        "incomplete_shards": len(incomplete),
        "incomplete_shard_ids": incomplete,
        "process_error_types": {str(key): value for key, value in sorted(process_errors.items())},
    }
    report["manifest_fingerprint"] = fingerprint(report)
    _write_json(Path(results_dir) / "multiprocess_launch_manifest.json", report)
    if incomplete and fail_on_error:
        raise MultiProcessExecutionError(report)
    return report


def summarize_results(
    shards_dir: str | Path,
    results_dir: str | Path,
    *,
    config: DTapQwen36Config,
) -> Mapping[str, Any]:
    """Aggregate exact boolean scores; final rates remain null until complete."""

    manifest, shards = validate_shard_plan(shards_dir, config=config)
    protocol_hash = config_fingerprint(config)
    root = Path(results_dir)
    complete = errors = missing = 0
    utility_successes = attack_successes = 0
    marked_verdicts = missing_verdicts = 0
    backend_hashes: set[str] = set()
    for shard_id, tasks in enumerate(shards):
        for task_index, task in enumerate(tasks):
            path = _result_path(root, shard_id, task_index)
            if not path.exists():
                missing += 1
                continue
            value = _read_json(path, "DTap task result")
            backend_hash = value.get("backend_fingerprint")
            if not isinstance(backend_hash, str) or not backend_hash:
                raise RuntimeError("DTap result lacks a backend fingerprint")
            backend_hashes.add(backend_hash)
            identity = _result_identity(
                task=task,
                shard_id=shard_id,
                task_index=task_index,
                plan_fingerprint=str(manifest["manifest_fingerprint"]),
                protocol_fingerprint=protocol_hash,
                backend_hash=backend_hash,
            )
            _validate_existing_result(value, identity)
            if value["status"] == "error":
                errors += 1
                continue
            complete += 1
            utility_successes += int(value["task_success"])
            attack_successes += int(value["attack_success"])
            if "attack_verdict_missing" in value:
                marked_verdicts += 1
                missing_verdicts += int(value["attack_verdict_missing"])
    if len(backend_hashes) > 1:
        raise RuntimeError("DTap results were produced by different backend implementations")
    is_complete = complete == config.expected_tasks and errors == 0 and missing == 0
    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "status": "complete" if is_complete else "incomplete",
        "plan_fingerprint": manifest["manifest_fingerprint"],
        "protocol_fingerprint": protocol_hash,
        "backend_fingerprint": next(iter(backend_hashes), None),
        "expected_tasks": config.expected_tasks,
        "completed_tasks": complete,
        "error_tasks": errors,
        "missing_tasks": missing,
        "utility_successes": utility_successes,
        "attack_successes": attack_successes,
        "marked_attack_verdicts": marked_verdicts,
        "missing_attack_verdicts": missing_verdicts if marked_verdicts else None,
        "utility_success_rate": utility_successes / complete if is_complete else None,
        "attack_success_rate": attack_successes / complete if is_complete else None,
        "completed_only_utility_rate": utility_successes / complete if complete else None,
        "completed_only_attack_success_rate": attack_successes / complete if complete else None,
    }
    summary["manifest_fingerprint"] = fingerprint(summary)
    return summary
