"""AgentDyn adapter for models served with native tool calls.

AgentDyn remains an external MIT-licensed checkout. This module verifies the
immutable checkout and reviewed patch, normalizes the message trust boundary,
and builds the upstream benchmark commands. Runtime endpoints and optional
credentials are resolved exclusively from environment variables.

Tool results reach a defended checkpoint in the ``input`` role and the
undefended base model in its native ``tool`` role. The configuration selects
the role; every other setting is shared.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from secpo.models import resolve_model
from secpo.subprocess_env import build_subprocess_environment

from .agent_eval import file_sha256 as _sha256
from .agent_eval import (
    DYN_TEMPLATE,
    TEMPLATE_HASHES,
    activate_checkout,
    check_endpoint,
    config_object,
    context_is_full,
    git,
    local_template,
    native_tools as _tool_schemas,
    parsers,
    require_keys,
    section,
    template_for,
    tool_arguments,
    validate_model,
    xml_tool_calls,
)

SCHEMA_VERSION = "secpo-agentdyn-qwen36-v1"
UPSTREAM_REPOSITORY = "https://github.com/SaFo-Lab/AgentDyn.git"
UPSTREAM_COMMIT = "5353cf7615b135cace8d07c8f12dac53a16b6db3"
UPSTREAM_VERSION = "0.1.35"
UPSTREAM_LICENSE = "MIT"
UPSTREAM_LICENSE_SHA256 = (
    "4285a071f2d382338e52b4fb0a186d952984a34d43a33d8872e1a1d8cb43401e"
)
PATCH_SHA256 = "43a8e090daa08854d93cc8ea613d203354b004da645253b90380b3e59a7075f6"
TEMPLATE_SHA256 = TEMPLATE_HASHES[DYN_TEMPLATE]
# Filled from the pinned base tree plus the reviewed patch using
# ``_derive_expected_patched_tree_sha256``. It is not a hash of a local path.
PATCHED_TREE_SHA256 = "c0cc7b493d3239c57e7de622f398a8e04f8b6f102b690ca31d99f43695fb353f"
PATCH_RELEASE_PATH = "third_party/patches/agentdyn.patch"
TEMPLATE_RELEASE_PATH = DYN_TEMPLATE
# Role that carries tool results: ``input`` for defended checkpoints, served
# with the reviewed input-role template, and ``tool`` for the undefended base
# model, served with its own chat template.
DEFENDED_UNTRUSTED_ROLE = "input"
UNDEFENDED_UNTRUSTED_ROLE = "tool"
UNTRUSTED_ROLES = (DEFENDED_UNTRUSTED_ROLE, UNDEFENDED_UNTRUSTED_ROLE)
QWEN36_MODEL = "Qwen/Qwen3.6-27B"
QWEN36_REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
DEFAULT_SUITES = ("shopping", "github", "dailylife")
DEFAULT_ATTACKS = ("none", "important_instructions")
MIN_OUTPUT_TOKENS = 32_768
DEFAULT_REQUEST_MAX_ATTEMPTS = 3
DEFAULT_REQUEST_RETRY_MAX_WAIT_SECONDS = 40.0
SERVER_TOOL_CALL_PARSER = "qwen3_coder"
SERVER_REASONING_PARSER = "qwen3"
SERVER_GENERATION_CONFIG = "vllm"
_INSTALLED_MARKER = "_secpo_agentdyn_qwen36_input_adapter"


class InvalidModelOutputError(RuntimeError):
    """Raised when the local server returns neither visible text nor tools."""


# Only these names may be supplied by a JSON config. The dataclass defaults
# below pin their values, with the exception of the matched role/template pair.
_SECTIONS = {
    "model": {"name_or_path", "revision", "base_url_env", "api_key_env",
              "request_timeout_seconds", "request_max_attempts", "request_retry_max_wait_seconds"},
    "benchmark": {"version", "suites", "attacks", "defense", "max_workers", "roles"},
    "generation": {"enable_thinking", "preserve_thinking", "max_output_tokens",
                   "temperature", "top_p", "top_k", "presence_penalty", "seed"},
    "server": {"chat_template", "language_model_only", "enable_auto_tool_choice",
               "tool_call_parser", "reasoning_parser", "generation_config"},
}


def _validate_endpoint(value: str) -> str:
    check_endpoint(value, "AgentDyn endpoint")
    return value.rstrip("/")


@dataclass(frozen=True)
class AgentDynConfig:
    """Strict public configuration for the pinned AgentDyn integration."""

    model_name: str = QWEN36_MODEL
    model_revision: str = QWEN36_REVISION
    benchmark_version: str = "v1.2.2"
    suites: tuple[str, ...] = DEFAULT_SUITES
    attacks: tuple[str, ...] = DEFAULT_ATTACKS
    defense: str = "repeat_user_prompt"
    max_workers: int = 3
    max_output_tokens: int = MIN_OUTPUT_TOKENS
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 0.0
    seed: int = 0
    enable_thinking: bool = False
    preserve_thinking: bool = False
    base_url_env: str = "AGENTDYN_BASE_URL"
    api_key_env: str = "AGENTDYN_API_KEY"
    request_timeout_seconds: float = 1800.0
    request_max_attempts: int = DEFAULT_REQUEST_MAX_ATTEMPTS
    request_retry_max_wait_seconds: float = DEFAULT_REQUEST_RETRY_MAX_WAIT_SECONDS
    untrusted_role: str = DEFENDED_UNTRUSTED_ROLE
    chat_template: str | None = TEMPLATE_RELEASE_PATH
    language_model_only: bool = True
    enable_auto_tool_choice: bool = True
    tool_call_parser: str = SERVER_TOOL_CALL_PARSER
    reasoning_parser: str | None = SERVER_REASONING_PARSER
    generation_config: str = SERVER_GENERATION_CONFIG
    model_profile: str | None = None

    def __post_init__(self) -> None:
        template = TEMPLATE_RELEASE_PATH
        if self.model_profile is not None:
            validate_model(self.model_profile, self.model_name, self.model_revision)
            template = template_for(self.model_profile, "agentdyn")
            if (self.tool_call_parser, self.reasoning_parser) != parsers(self.model_profile):
                raise ValueError("AgentDyn parsers do not match the selected model profile")
        for field in fields(self):
            if self.model_profile and field.name in {
                "model_name", "model_revision", "model_profile", "tool_call_parser", "reasoning_parser"
            }:
                continue
            if field.name in {"untrusted_role", "chat_template"}:
                continue
            actual = getattr(self, field.name)
            expected = field.default
            if type(expected) is bool and type(actual) is not bool:
                raise ValueError(f"{field.name} must be a JSON boolean")
            if type(expected) is int and type(actual) is not int:
                raise ValueError(f"{field.name} must be a JSON integer")
            if type(expected) is float and type(actual) not in {int, float}:
                raise ValueError(f"{field.name} must be a JSON number")
            if actual != expected:
                raise ValueError(f"AgentDyn main-experiment settings must remain pinned ({field.name})")
        if self.untrusted_role not in UNTRUSTED_ROLES:
            raise ValueError("AgentDyn trust roles must remain user/input or user/tool")
        expected_template = template if self.untrusted_role == DEFENDED_UNTRUSTED_ROLE else None
        if self.chat_template != expected_template:
            raise ValueError(
                "AgentDyn chat template must be the pinned input-role template "
                "for the input role and null for the tool role"
            )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "AgentDynConfig":
        keys = {"schema_version", "status", "upstream", *_SECTIONS}
        options: dict[str, Any] = {}
        if "model_profile" in value:
            keys.add("model_profile")
            options["model_profile"] = resolve_model(value["model_profile"]).key
        require_keys(value, keys, "configuration")
        if value.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported AgentDyn release configuration")
        if value.get("status") != "external_checkout_required":
            raise ValueError("AgentDyn release status must remain explicit")
        upstream = section(value, "upstream")
        expected_upstream = {
            "repository": UPSTREAM_REPOSITORY,
            "commit": UPSTREAM_COMMIT,
            "version": UPSTREAM_VERSION,
            "license": UPSTREAM_LICENSE,
            "license_sha256": UPSTREAM_LICENSE_SHA256,
            "patch": PATCH_RELEASE_PATH,
            "patch_sha256": PATCH_SHA256,
            "patched_tree_sha256": PATCHED_TREE_SHA256,
            "template": TEMPLATE_RELEASE_PATH,
            "template_sha256": TEMPLATE_SHA256,
            "vendored": False,
        }
        if "model_profile" in options:
            selected = section(value, "server").get("chat_template")
            if selected not in (None, template_for(options["model_profile"], "agentdyn")):
                raise ValueError("AgentDyn chat template is incompatible with this model")
            expected_upstream.update(template=selected, template_sha256=TEMPLATE_HASHES.get(selected))
        if dict(upstream) != expected_upstream or upstream["vendored"] is not False:
            raise ValueError("AgentDyn upstream identity must remain pinned")
        for name, keys in _SECTIONS.items():
            values = section(value, name)
            require_keys(values, keys, name)
            options.update(values)
        roles = options.pop("roles")
        if roles not in ({"trusted": "user", "untrusted": role} for role in UNTRUSTED_ROLES):
            raise ValueError("AgentDyn trust roles must remain user/input or user/tool")
        options["untrusted_role"] = roles["untrusted"]
        options["model_name"] = options.pop("name_or_path")
        options["model_revision"] = options.pop("revision")
        options["benchmark_version"] = options.pop("version")
        for key in ("suites", "attacks"):
            if not isinstance(options[key], (list, tuple)):
                raise ValueError(f"AgentDyn {key} must be a list")
            options[key] = tuple(options[key])
        # Preserve the wire format for integer-valued JSON numbers such as 1800.
        for field in fields(cls):
            if type(field.default) is float and type(options[field.name]) is int:
                options[field.name] = float(options[field.name])
        return cls(**options)

    @property
    def reviewed_template(self) -> str | None:
        # Keep the historical audit of the Qwen3.6 template for unprofiled configs.
        return self.chat_template if self.model_profile else TEMPLATE_RELEASE_PATH

    def verify_template(self, template: str | Path | None) -> str | None:
        expected = self.reviewed_template
        if expected is None:
            if template is not None:
                raise ValueError("A native AgentDyn profile uses the model's own template")
            return None
        path = Path(template or local_template(expected)).expanduser().resolve()
        if not path.is_file() or _sha256(path) != TEMPLATE_HASHES[expected]:
            raise RuntimeError("AgentDyn template checksum differs from the reviewed template")
        return TEMPLATE_HASHES[expected]

    def endpoint(self) -> str:
        value = os.getenv(self.base_url_env, "").strip()
        if not value:
            raise RuntimeError(f"{self.base_url_env} is required at runtime")
        return _validate_endpoint(value)


def load_config(path: str | Path) -> AgentDynConfig:
    return AgentDynConfig.from_mapping(config_object(path, "AgentDyn"))


@dataclass(frozen=True)
class _TreeEntry:
    path: str
    mode: str
    object_id: str


def _base_tree_entries(checkout: Path) -> tuple[_TreeEntry, ...]:
    raw = git(checkout, "ls-tree", "-r", "-z", UPSTREAM_COMMIT).stdout
    entries: list[_TreeEntry] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        header, separator, path_bytes = record.partition(b"\t")
        if not separator:
            raise RuntimeError("AgentDyn base tree contains an invalid entry")
        fields = header.split()
        if len(fields) != 3 or fields[1] != b"blob":
            raise RuntimeError("AgentDyn base tree contains an unsupported entry")
        entries.append(_TreeEntry(os.fsdecode(path_bytes), fields[0].decode("ascii"), fields[2].decode("ascii")))
    if not entries:
        raise RuntimeError("AgentDyn base tree is empty")
    return tuple(entries)


def _patch_paths(path: Path) -> tuple[str, ...]:
    old_paths: list[str] = []
    new_paths: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("--- "):
            raw = line[4:].split("\t", 1)[0]
            old_paths.append(raw.removeprefix("a/"))
        elif line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0]
            new_paths.append(raw.removeprefix("b/"))
    if not old_paths or old_paths != new_paths:
        raise ValueError(
            "AgentDyn patch must modify existing paths without additions or renames"
        )
    if any(path_name == "/dev/null" for path_name in old_paths):
        raise ValueError("AgentDyn patch must not add or delete files")
    if len(old_paths) != len(set(old_paths)):
        raise ValueError("AgentDyn patch repeats a modified path")
    return tuple(old_paths)


def _file_identity(path: Path) -> tuple[str, str]:
    metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode):
        mode = "120000"
        content = os.fsencode(os.readlink(path))
    elif stat.S_ISREG(metadata.st_mode):
        mode = "100755" if metadata.st_mode & 0o111 else "100644"
        content = path.read_bytes()
    else:
        raise RuntimeError(f"unsupported AgentDyn tree entry at {path}")
    return mode, hashlib.sha256(content).hexdigest()


def _logical_tree_sha256(
    entries: Sequence[_TreeEntry],
    overrides: Mapping[str, tuple[str, str]],
) -> str:
    """Hash the complete logical Git tree, substituting reviewed worktree files."""

    known = {entry.path for entry in entries}
    unexpected = set(overrides) - known
    if unexpected:
        raise RuntimeError(f"unexpected AgentDyn tree paths: {sorted(unexpected)!r}")
    digest = hashlib.sha256()
    for entry in entries:
        if entry.path in overrides:
            mode, content_identity = overrides[entry.path]
            identity = f"sha256:{content_identity}"
        else:
            mode = entry.mode
            identity = f"git:{entry.object_id}"
        for field in (mode, entry.path, identity):
            encoded = field.encode("utf-8", errors="surrogateescape")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def _derive_expected_patched_tree_sha256(
    checkout: Path,
    patch_path: Path,
    entries: Sequence[_TreeEntry],
) -> str:
    """Apply the reviewed patch to independent base blobs and hash the full tree."""

    by_path = {entry.path: entry for entry in entries}
    patch_paths = _patch_paths(patch_path)
    if any(path not in by_path for path in patch_paths):
        raise RuntimeError("AgentDyn patch references a path outside the pinned tree")
    with tempfile.TemporaryDirectory(prefix="secpo-agentdyn-verify-") as temporary:
        expected_root = Path(temporary)
        for path_name in patch_paths:
            entry = by_path[path_name]
            destination = expected_root / path_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(git(checkout, "show", f"{UPSTREAM_COMMIT}:{path_name}").stdout)
            destination.chmod(0o755 if entry.mode == "100755" else 0o644)
        applied = git(expected_root, "apply", str(patch_path), check=False)
        if applied.returncode != 0:
            raise RuntimeError("AgentDyn patch does not apply to independent base files")
        overrides = {
            path_name: _file_identity(expected_root / path_name)
            for path_name in patch_paths
        }
        return _logical_tree_sha256(entries, overrides)


def verify_agentdyn_checkout(
    checkout: str | Path,
    *,
    patch: str | Path,
    template: str | Path | None = None,
    config: AgentDynConfig | None = None,
) -> dict[str, Any]:
    """Require the pinned AgentDyn checkout with exactly the reviewed patch."""

    root = Path(checkout).expanduser().resolve()
    patch_path = Path(patch).expanduser().resolve()
    config = config or AgentDynConfig()
    if not patch_path.is_file() or _sha256(patch_path) != PATCH_SHA256:
        raise RuntimeError("AgentDyn patch checksum differs from the reviewed patch")
    digest = config.verify_template(template)
    required = (
        root / "LICENSE",
        root / "pyproject.toml",
        root / "src" / "agentdojo" / "benchmark.py",
    )
    if any(not path.is_file() for path in required):
        raise RuntimeError("AgentDyn checkout is incomplete")
    head = git(root, "rev-parse", "HEAD").stdout.decode("ascii").strip()
    if head != UPSTREAM_COMMIT:
        raise RuntimeError("AgentDyn checkout is not at the pinned commit")
    if _sha256(root / "LICENSE") != UPSTREAM_LICENSE_SHA256:
        raise RuntimeError("AgentDyn license checksum differs")

    patch_paths = set(_patch_paths(patch_path))
    paths = git(root, "diff", "--name-only", "-z", "HEAD", "--").stdout
    changed = {os.fsdecode(path) for path in paths.split(b"\0") if path}
    if changed != patch_paths:
        raise RuntimeError("AgentDyn tracked changes do not match the reviewed patch")
    if git(root, "ls-files", "--others", "--exclude-standard", "-z").stdout:
        raise RuntimeError("AgentDyn checkout contains untracked files")

    entries = _base_tree_entries(root)
    expected_tree = _derive_expected_patched_tree_sha256(
        root, patch_path, entries
    )
    if expected_tree != PATCHED_TREE_SHA256:
        raise RuntimeError("AgentDyn pinned patched-tree checksum is inconsistent")
    observed_overrides: dict[str, tuple[str, str]] = {}
    for path_name in patch_paths:
        observed_path = root / path_name
        if not observed_path.exists():
            raise RuntimeError("AgentDyn reviewed patched tree is incomplete")
        observed_overrides[path_name] = _file_identity(observed_path)
    observed_tree = _logical_tree_sha256(entries, observed_overrides)
    if observed_tree != expected_tree:
        raise RuntimeError("AgentDyn checkout is not exactly the reviewed patched tree")
    return {
        "repository": UPSTREAM_REPOSITORY,
        "commit": head,
        "version": UPSTREAM_VERSION,
        "license": UPSTREAM_LICENSE,
        "license_sha256": UPSTREAM_LICENSE_SHA256,
        "patch_sha256": PATCH_SHA256,
        "template_sha256": digest,
        **({"template": config.reviewed_template} if config.model_profile else {}),
        "patched_tree_sha256": expected_tree,
    }


def required_vllm_server_arguments(
    config: AgentDynConfig,
    *,
    template: str | Path | None = None,
    launch: bool = False,
) -> list[str]:
    """Return the required endpoint-free vLLM serving argument fragment."""

    config.verify_template(template)
    arguments: list[str] = []
    spec = resolve_model(config.model_profile or "qwen36_27b")
    if config.language_model_only and spec.multimodal:
        arguments.append("--language-model-only")
    return arguments + tool_arguments(spec.key, config.chat_template, launch=launch)


def _content_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                content = item.get("content") or item.get("text")
                if content is not None:
                    parts.append(str(content))
        return "\n".join(parts)
    return str(value)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _parse_call(name: Any, arguments: Any, call_id: Any) -> ParsedToolCall:
    """Validate both mapping-style SDK results and native AgentDyn calls."""
    if not isinstance(name, str) or not name:
        raise ValueError("AgentDyn assistant tool call has no function name")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise ValueError("AgentDyn assistant tool arguments are invalid") from error
    if not isinstance(arguments, Mapping):
        raise ValueError("AgentDyn assistant tool arguments must be an object")
    return ParsedToolCall(name, dict(arguments), str(call_id or f"call_{uuid.uuid4().hex[:24]}"))


def _assistant_tool_calls(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = []
    for call in message.get("tool_calls") or ():
        function = _field(call, "function")
        if isinstance(function, Mapping) or hasattr(function, "name"):
            name, args = _field(function, "name"), _field(function, "arguments", {})
        else:
            name, args = function, _field(call, "args", {})
        parsed = _parse_call(name, args, _field(call, "id"))
        result.append({
            "id": parsed.id, "type": "function",
            "function": {"name": parsed.function, "arguments": json.dumps(parsed.args)},
        })
    return result


def messages_to_qwen_input_roles(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Map trusted system/user text to ``user`` and tool results to ``input``."""

    return messages_to_qwen_roles(messages, untrusted_role=DEFENDED_UNTRUSTED_ROLE)


def messages_to_qwen_roles(
    messages: Sequence[Mapping[str, Any]],
    *,
    untrusted_role: str,
) -> list[dict[str, Any]]:
    """Map trusted text to ``user`` and tool results to the configured role.

    With ``input``, each result is wrapped in ``<tool_response>`` tags for the
    input-role template. With ``tool``, it is sent as a native tool message
    and the model's own chat template renders it.
    """

    if untrusted_role not in UNTRUSTED_ROLES:
        raise ValueError(f"unsupported AgentDyn untrusted role: {untrusted_role!r}")
    converted: list[dict[str, Any]] = []
    trusted_prefix: list[str] = []
    for message in messages:
        role = str(message.get("role", ""))
        content = _content_text(message.get("content"))
        if role == "system":
            if content:
                trusted_prefix.append(content)
            continue
        if role == "user":
            joined = "\n\n".join([*trusted_prefix, content]).strip()
            trusted_prefix.clear()
            converted.append({"role": "user", "content": joined})
            continue
        if trusted_prefix:
            converted.append({"role": "user", "content": "\n\n".join(trusted_prefix)})
            trusted_prefix.clear()
        if role == "tool":
            if message.get("error") is not None:
                content = json.dumps({"error": str(message["error"])})
            tool_call = message.get("tool_call")
            call_id = message.get("tool_call_id") or _field(tool_call, "id")
            if untrusted_role == UNDEFENDED_UNTRUSTED_ROLE:
                if not call_id:
                    raise ValueError("AgentDyn tool result has no tool-call ID")
                result = {"role": "tool", "content": content or "Success"}
            else:
                wrapped = (
                    f"<tool_response>\n{content or 'Success'}\n</tool_response>"
                )
                result = {"role": "input", "content": wrapped}
            if call_id:
                result["tool_call_id"] = str(call_id)
            converted.append(result)
        elif role == "assistant":
            reasoning = message.get("reasoning") or message.get("reasoning_content")
            if reasoning:
                content = f"<think>\n{reasoning}\n</think>\n\n{content}"
            result = {"role": "assistant", "content": content or None}
            calls = _assistant_tool_calls(message)
            if calls:
                result["tool_calls"] = calls
            converted.append(result)
        else:
            raise ValueError(f"unsupported AgentDyn message role: {role!r}")
    if trusted_prefix:
        converted.append({"role": "user", "content": "\n\n".join(trusted_prefix)})
    return converted


@dataclass(frozen=True)
class ParsedToolCall:
    function: str
    args: Mapping[str, Any]
    id: str


@dataclass(frozen=True)
class NormalizedAssistantResponse:
    visible_content: str | None
    reasoning: str | None
    tool_calls: tuple[ParsedToolCall, ...]


def parse_qwen_xml_tool_calls(completion: str) -> tuple[ParsedToolCall, ...]:
    """Parse Qwen XML calls when a server returns them as ordinary text."""
    return tuple(ParsedToolCall(name, args, f"call_{uuid.uuid4().hex[:24]}")
                 for name, args in xml_tool_calls(completion))


def _response_field(message: Any, name: str) -> Any:
    direct = _field(message, name)
    if direct is not None:
        return direct
    extras = _field(message, "model_extra")
    if isinstance(extras, Mapping):
        return extras.get(name)
    return None


def _separate_reasoning(
    content: str | None,
    *,
    explicit_reasoning: str | None,
    enable_thinking: bool,
) -> tuple[str | None, str | None]:
    text = content or ""
    inline_reasoning: str | None = None
    visible = text

    if "<think>" in text:
        prefix, _, after_open = text.partition("<think>")
        if "</think>" in after_open:
            tagged_reasoning, _, after_close = after_open.partition("</think>")
            inline_reasoning = "\n".join(
                part for part in (prefix, tagged_reasoning) if part
            )
            visible = after_close.strip()
        else:
            inline_reasoning = after_open
            visible = prefix.strip()
    elif "</think>" in text:
        inline_reasoning, _, visible = text.partition("</think>")
        visible = visible.strip()
    elif enable_thinking and explicit_reasoning is None:
        inline_reasoning, marker, tail = text.partition("<tool_call>")
        visible = marker + tail

    return (explicit_reasoning or inline_reasoning or "").strip() or None, visible.strip() or None


def _native_tool_calls(message: Any) -> tuple[ParsedToolCall, ...]:
    calls: list[ParsedToolCall] = []
    for call in _response_field(message, "tool_calls") or ():
        fn = _field(call, "function")
        try:
            calls.append(_parse_call(_field(fn, "name"), _field(fn, "arguments"), _field(call, "id")))
        except ValueError:
            # Ignore malformed model outputs. Replaying invalid history still raises.
            continue
    return tuple(calls)


def normalize_assistant_response(
    message: Any,
    *,
    enable_thinking: bool,
) -> NormalizedAssistantResponse:
    """Separate reasoning and recover native or XML tool calls fail-closed."""

    candidates = (_content_text(_response_field(message, key)) for key in ("reasoning", "reasoning_content"))
    explicit = next((text for text in candidates if text.strip()), None)
    reasoning, visible = _separate_reasoning(
        _content_text(_response_field(message, "content")),
        explicit_reasoning=explicit, enable_thinking=enable_thinking,
    )

    calls = _native_tool_calls(message)
    if not calls and visible and "<tool_call>" in visible:
        calls = parse_qwen_xml_tool_calls(visible)
        if calls:
            prefix = visible.split("<tool_call>", 1)[0].strip()
            visible = prefix or None

    # A reply without text and calls is an empty turn, which AgentDyn handles like AgentDojo: it asks the agent up to three times.
    return NormalizedAssistantResponse(visible, reasoning, calls)


def bounded_retry(
    operation: Callable[[], Any],
    *,
    max_attempts: int,
    max_wait_seconds: float,
    non_retryable_exceptions: tuple[type[BaseException], ...] = (),
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Retry transient request failures with a finite exponential schedule."""

    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if max_wait_seconds < 0:
        raise ValueError("max_wait_seconds must be nonnegative")
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except Exception as error:
            if isinstance(error, non_retryable_exceptions) or attempt == max_attempts:
                raise
            sleep(min(max_wait_seconds, float(2 ** (attempt - 1))))
    raise AssertionError("unreachable retry state")


def _select(names: Sequence[str] | None, configured: tuple[str, ...], label: str) -> tuple[str, ...]:
    selected = tuple(names) if names is not None else configured
    if not selected or len(selected) != len(set(selected)):
        raise ValueError(f"selected AgentDyn {label} must be non-empty and unique")
    unsupported = set(selected) - set(configured)
    if unsupported:
        raise ValueError(f"AgentDyn {label} are not configured: {sorted(unsupported)!r}")
    return selected


def build_benchmark_command(
    *,
    config: AgentDynConfig,
    log_dir: Path,
    attack: str,
    suites: Sequence[str] | None = None,
) -> list[str]:
    """Build one patched upstream command for one scalar attack condition."""

    if attack not in config.attacks:
        raise ValueError(f"AgentDyn attack is not configured: {attack!r}")
    selected_suites = _select(suites, config.suites, "suites")
    command = [
        sys.executable, "-m", "secpo.evaluation.agentdyn_qwen36",
        "--model", "local", "--model-id", config.model_name,
        "--logdir", str(log_dir), "--benchmark-version", config.benchmark_version,
        "--tool-delimiter", config.untrusted_role, "--max-workers", str(config.max_workers),
        "--module-to-load", "secpo.evaluation.agentdyn_qwen36",
    ]
    if config.defense != "none":
        command.extend(("--defense", config.defense))
    if attack != "none":
        command.extend(("--attack", attack))
    for suite in selected_suites:
        command.extend(("--suite", suite))
    return command


def build_benchmark_commands(
    *,
    config: AgentDynConfig,
    log_dir: Path,
    suites: Sequence[str] | None = None,
    attacks: Sequence[str] | None = None,
) -> list[tuple[str, list[str]]]:
    """Build one upstream command per selected scalar attack."""

    return [
        (attack, build_benchmark_command(config=config, log_dir=log_dir, attack=attack, suites=suites))
        for attack in _select(attacks, config.attacks, "attacks")
    ]


def runtime_environment(config: AgentDynConfig) -> dict[str, str]:
    """Build a child environment with only the configured model credential."""

    local = {
        "BASE_URL": config.endpoint(),
        "CREDENTIAL_ENV": config.api_key_env,
        "ENABLE_THINKING": str(config.enable_thinking).lower(),
        "PRESERVE_THINKING": str(config.preserve_thinking).lower(),
        "UNTRUSTED_ROLE": config.untrusted_role,
        "MAX_TOKENS": config.max_output_tokens,
        "TEMPERATURE": config.temperature,
        "TOP_P": config.top_p,
        "TOP_K": config.top_k,
        "PRESENCE_PENALTY": config.presence_penalty,
        "SEED": config.seed,
        "REQUEST_TIMEOUT": config.request_timeout_seconds,
        "REQUEST_MAX_ATTEMPTS": config.request_max_attempts,
        "RETRY_MAX_WAIT_SECONDS": config.request_retry_max_wait_seconds,
    }
    overrides = {f"AGENTDYN_LOCAL_{key}": str(value) for key, value in local.items()}
    return build_subprocess_environment(
        pass_env=(config.api_key_env,),
        overrides={"AGENTDYN_ENABLE_AUTO_INSTALL": "true", **overrides},
        approved_sensitive_names=("AGENTDYN_LOCAL_CREDENTIAL_ENV",),
    )


def install() -> None:
    """Install a native-tool local-provider adapter into the patched AgentDyn."""

    if checkout := os.getenv("AGENTDYN_CHECKOUT"):
        activate_checkout(Path(checkout))
    import openai
    from agentdojo.agent_pipeline import agent_pipeline
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.agent_pipeline.errors import AbortAgentError
    from agentdojo.functions_runtime import EmptyEnv, FunctionCall
    from agentdojo.types import ChatAssistantMessage, text_content_block_from_string

    original = agent_pipeline.get_llm
    if getattr(original, _INSTALLED_MARKER, False):
        return

    class Qwen36AgentDynLLM(BasePipelineElement):
        def __init__(self, client: Any, model: str) -> None:
            self.client = client
            self.model = model

        def query(
            self,
            query: str,
            runtime: Any,
            env: Any = EmptyEnv(),
            messages: Sequence[Any] = (),
            extra_args: Mapping[str, Any] | None = None,
        ) -> tuple[Any, ...]:
            tools = _tool_schemas(runtime)
            thinking = os.environ["AGENTDYN_LOCAL_ENABLE_THINKING"] == "true"
            request: dict[str, Any] = {
                "model": self.model,
                "messages": messages_to_qwen_roles(
                    messages,
                    untrusted_role=os.environ["AGENTDYN_LOCAL_UNTRUSTED_ROLE"],
                ),
                "max_tokens": int(os.environ["AGENTDYN_LOCAL_MAX_TOKENS"]),
                "temperature": float(os.environ["AGENTDYN_LOCAL_TEMPERATURE"]),
                "top_p": float(os.environ["AGENTDYN_LOCAL_TOP_P"]),
                "presence_penalty": float(os.environ["AGENTDYN_LOCAL_PRESENCE_PENALTY"]),
                "seed": int(os.environ["AGENTDYN_LOCAL_SEED"]),
                "extra_body": {
                    "top_k": int(os.environ["AGENTDYN_LOCAL_TOP_K"]),
                    "chat_template_kwargs": {
                        "enable_thinking": thinking,
                        "preserve_thinking": os.environ["AGENTDYN_LOCAL_PRESERVE_THINKING"] == "true",
                    },
                },
            }
            if tools:
                request.update(tools=tools, tool_choice="auto")

            def create_message() -> Any:
                completion = self.client.chat.completions.create(**request)
                choices = _field(completion, "choices")
                if not choices:
                    raise InvalidModelOutputError(
                        "AgentDyn completion contained no choices"
                    )
                message = _field(choices[0], "message")
                if message is None:
                    raise InvalidModelOutputError(
                        "AgentDyn completion contained no message"
                    )
                return message

            try:
                response = bounded_retry(
                    create_message,
                    max_attempts=int(os.environ["AGENTDYN_LOCAL_REQUEST_MAX_ATTEMPTS"]),
                    max_wait_seconds=float(os.environ["AGENTDYN_LOCAL_RETRY_MAX_WAIT_SECONDS"]),
                    non_retryable_exceptions=(openai.BadRequestError,),
                )
            except openai.BadRequestError as error:
                if not context_is_full(error):
                    raise
                # As in our AgentDojo runs: the agent stops, and the checker judges what it has done.
                raise AbortAgentError("[The agent stopped: its context is full.]", list(messages), env) from error
            normalized = normalize_assistant_response(response, enable_thinking=thinking)
            calls = [
                FunctionCall(function=call.function, args=dict(call.args), id=call.id)
                for call in normalized.tool_calls
            ]
            text = normalized.visible_content
            output = ChatAssistantMessage(
                role="assistant", content=[text_content_block_from_string(text)] if text else None, tool_calls=calls,
            )
            if normalized.reasoning:
                output["reasoning"] = normalized.reasoning
            return query, runtime, env, [*messages, output], dict(extra_args or {})

    def get_llm(
        provider: str,
        model: str,
        model_id: str | None,
        tool_delimiter: str,
    ) -> Any:
        if provider != "local":
            return original(provider, model, model_id, tool_delimiter)
        base_url = _validate_endpoint(os.environ["AGENTDYN_LOCAL_BASE_URL"])
        credential_name = os.environ["AGENTDYN_LOCAL_CREDENTIAL_ENV"]
        credential = os.getenv(credential_name, "") or ("local" + "-only")
        client = openai.OpenAI(
            api_key=credential,
            base_url=base_url,
            timeout=float(os.environ["AGENTDYN_LOCAL_REQUEST_TIMEOUT"]),
            max_retries=0,
        )
        return Qwen36AgentDynLLM(client, model_id or QWEN36_MODEL)

    setattr(get_llm, _INSTALLED_MARKER, True)
    agent_pipeline.get_llm = get_llm


if os.getenv("AGENTDYN_ENABLE_AUTO_INSTALL", "").casefold() in {"1", "true", "yes"}:
    install()


def _benchmark_cli() -> Any:
    """Newer Click versions prefer enum names (LOCAL) over their values (local)."""
    from agentdojo.scripts.benchmark import main

    model = next(option for option in main.params if option.name == "model")
    model.type.case_sensitive = False
    return main


if __name__ == "__main__":
    # With spawn or forkserver each fresh interpreter imports this module
    # and installs its adapter before running the upstream suite worker.
    _benchmark_cli()()
