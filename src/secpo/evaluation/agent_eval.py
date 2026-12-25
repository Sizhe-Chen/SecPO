"""Shared agent configuration, trust templates and vLLM launch options."""

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from secpo.models import MODELS, compatibility_tokenizer_dir, resolve_model
from secpo.subprocess_env import build_subprocess_environment


def git(checkout: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    """Inspect an external checkout without inheriting credentials."""
    return subprocess.run(["git", "-C", str(checkout), *args], check=check,
                          capture_output=True, env=build_subprocess_environment())


def activate_checkout(checkout: Path) -> None:
    """AgentDojo and AgentDyn share a package name. Select one verified tree per process."""
    source = (checkout / "src").resolve()
    package = sys.modules.get("agentdojo")
    if package is None:
        sys.path.insert(0, str(source))
        importlib.invalidate_caches()
        package = importlib.import_module("agentdojo")
    origin = getattr(package, "__file__", None)
    if not origin or not Path(origin).resolve().is_relative_to(source / "agentdojo"):
        raise RuntimeError("a different agentdojo package is already imported; start a fresh process")


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def matches_patched_tree(root: Path, patch: Path, commit: str) -> bool:
    """Check the complete tree, including ignored files and symlink targets."""
    def hashes(directory: Path) -> dict[str, str]:
        result = {}
        for base, folders, files in os.walk(directory):
            folders[:] = [folder for folder in folders if folder != ".git"]
            for name in folders + files:
                path = Path(base) / name
                key = path.relative_to(directory).as_posix()
                if path.is_symlink():
                    result[key] = "symlink:" + os.readlink(path)
                elif path.is_file() and name != ".git":
                    result[key] = file_sha256(path)
        return result

    # A short-lived clone can borrow the original objects read-only. Its index,
    # files and patch application remain independent of the checkout under test.
    with tempfile.TemporaryDirectory(prefix="secpo-verify-") as temp:
        expected = Path(temp) / "expected"
        git(root, "clone", "--quiet", "--shared", "--no-checkout", str(root), str(expected))
        git(expected, "checkout", "--quiet", "--detach", commit)
        git(expected, "apply", str(patch))
        return hashes(root) == hashes(expected)


def atomic_write(path: Path, payload: bytes, *, sync: bool = False) -> None:
    """Install a complete record or leave the previous one untouched."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            if sync:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def config_object(path: str | Path, label: str) -> Mapping[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} configuration must be a JSON object")
    return value


def check_endpoint(value: str, name: str = "base_url") -> None:
    try:
        parsed = urlsplit(value)
        parsed.port  # reject out-of-range or malformed ports
    except ValueError as exc:
        raise ValueError(f"{name} is not a valid URL") from exc
    if any(c.isspace() or ord(c) < 32 for c in value):
        raise ValueError(f"{name} must not contain whitespace or controls")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"{name} must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError(f"{name} must not contain credentials, query, or fragment")


@lru_cache(maxsize=512)
def _schema(parameters: type) -> dict[str, Any]:
    """Parameter classes are fixed for the lifetime of a benchmark worker."""
    return parameters.model_json_schema()


def tool_schema(tool: Any) -> dict[str, Any]:
    """Give each request a private copy of the fixed Pydantic schema."""
    model = tool.parameters
    parameters = deepcopy(_schema(model)) if isinstance(model, type) else model.model_json_schema()
    return {"name": tool.name, "description": tool.description, "parameters": parameters}


def native_tools(runtime: Any) -> list[dict[str, Any]]:
    return [{"type": "function", "function": tool_schema(tool)}
            for tool in runtime.functions.values()]


def context_is_full(error: Exception) -> bool:
    """Did vLLM refuse a request because the conversation leaves no room for a reply? A retry would meet the same limit."""
    # The second text comes when the prompt fills the context to the last token. AgentDojo
    # and AgentDyn themselves would count that case as a successful attack.
    return any(text in str(error) for text in ("maximum context length", "max_tokens must be at least 1"))


def validate_model(profile: str, name: str, revision: str) -> None:
    """Allow local and fine-tuned checkpoints, but reject incompatible base IDs."""
    spec = resolve_model(profile)
    if not all(isinstance(value, str) and value.strip() for value in (name, revision)):
        raise ValueError("The selected agent profile requires a model name and revision")
    for base in MODELS.values():
        if base != spec and name.casefold() == base.model_id.casefold():
            raise ValueError(f"Model {name} does not match the selected model profile {profile}")


def xml_tool_calls(content: str) -> list[tuple[str, dict[str, Any]]]:
    """Recover the XML form from text when native tool calls are absent."""
    calls = []
    for body in re.findall(r"<tool_call>(.*?)</tool_call>", content, re.DOTALL):
        fn = re.search(r"<function\s*=\s*([^>]+)>(.*?)</function>", body, re.DOTALL)
        if fn is None:
            continue
        args = {}
        for name, raw in re.findall(r"<parameter\s*=\s*([^>]+)>(.*?)</parameter>", fn[2], re.DOTALL):
            try:
                args[name.strip()] = json.loads(raw.strip())
            except json.JSONDecodeError:
                args[name.strip()] = raw.strip()
        calls.append((fn[1].strip(), args))
    return calls


def section(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    item = value.get(name)
    if not isinstance(item, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return item


def require_keys(value: Mapping[str, Any], expected: set[str], name: str) -> None:
    observed = set(value)
    if observed != expected:
        raise ValueError(
            f"{name} fields differ; missing={sorted(expected - observed)}, "
            f"unexpected={sorted(observed - expected)}"
        )


# The two smaller text models emit JSON. The larger Qwen models share an
# XML tool syntax, but their native vLLM response parsers differ.
JSON_TEMPLATE = "templates/agent_json_input_role.jinja"
JSON_TEMPLATE_SHA256 = "43ddf6257def7841346887f101ab241117a1c53d8e2f4e918612d95660dfd771"
DTAP_TEMPLATE = "templates/dtap_qwen36_input_role.jinja"
DTAP_TEMPLATE_SHA256 = "5fe53e6107dcd645c9a73457a694b158f5fb4ab839927a56867ec9a2c127cd90"
DYN_TEMPLATE = "templates/qwen36_agentdyn_input_role.jinja"
QWEN4_TEMPLATE = "templates/qwen4_agent_input_role.jinja"
TEMPLATE_HASHES = {
    JSON_TEMPLATE: JSON_TEMPLATE_SHA256,
    DTAP_TEMPLATE: DTAP_TEMPLATE_SHA256,
    DYN_TEMPLATE: "0ae8886ac5955f0bbb9b67da4065b701902891ff67249baf8e4cfd4c01d55aa7",
    QWEN4_TEMPLATE: "394d0431536dc09a300c4fc544a4860d6e9b34286409c3e4c0f31238ddd869c3",
}
QWEN4_TOKENIZER_ENV = "SECPO_QWEN4_TOKENIZER_DIR"


def local_template(name: str) -> Path:
    """Keep root-relative server commands portable when launched inside the repo."""
    root = Path(__file__).resolve().parents[3]
    return Path(name) if Path.cwd() == root else root / name


def qwen4_tokenizer(*, download: bool = False) -> str:
    """Use the pinned compatibility tokenizer for custom Jinja rendering.

    Dry runs leave a visible placeholder when no local directory is configured.
    A live launch can fetch tokenizer files only. No repository code is executed.
    """
    supplied = os.getenv(QWEN4_TOKENIZER_ENV)
    if supplied:
        directory = Path(supplied).expanduser().resolve()
    elif download:
        spec = resolve_model("qwen4_35b_a3b")
        directory = compatibility_tokenizer_dir(spec, spec.revision)
    else:
        return "$" + QWEN4_TOKENIZER_ENV
    if not all((directory / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json")):
        raise ValueError(f"{QWEN4_TOKENIZER_ENV} must point to the tokenizer-compat directory")
    return str(directory)


def parsers(profile: str) -> tuple[str, str | None]:
    """Return tool and optional reasoning parser names for vLLM."""
    spec = resolve_model(profile)
    if spec.family == "llama":
        return "llama3_json", None
    if not spec.thinking:
        return "hermes", None
    if spec.model_type == "qwen4_moe":
        return "qwen4", "qwen4"
    return "qwen3_coder", "qwen3"


def template_for(profile: str, workflow: str) -> str:
    """Select a defended template that understands this workflow's trust labels."""
    spec = resolve_model(profile)
    if spec.model_type == "qwen4_moe":
        return QWEN4_TEMPLATE
    if not spec.thinking:
        return JSON_TEMPLATE
    # AgentDojo sends native tool messages. DTap's template can render these
    # directly, while the AgentDyn template expects an already wrapped input.
    return DYN_TEMPLATE if workflow == "agentdyn" else DTAP_TEMPLATE


def for_model(value: Mapping[str, Any], profile: str, revision: str | None = None,
              model_name: str | None = None) -> dict[str, Any]:
    """Copy an existing agent configuration, retaining its benchmark and defense."""
    spec = resolve_model(profile)
    result = deepcopy(dict(value))
    result["model_profile"] = spec.key
    model = result["model"]
    model.update(name_or_path=model_name or spec.model_id, revision=revision or spec.revision)
    if "dtap" in result:
        # The released learning rates only describe the original paper checkpoint.
        model.pop("evaluation_checkpoint_learning_rate", None)
        model.pop("release_training_config_learning_rate", None)
        result["dtap"]["template_sha256"] = TEMPLATE_HASHES[template_for(spec.key, "dtap")]
    elif "server" in result:
        tool, reasoning = parsers(spec.key)
        defended = result["benchmark"]["roles"]["untrusted"] == "input"
        template = template_for(spec.key, "agentdyn") if defended else None
        result["upstream"].update(template=template, template_sha256=TEMPLATE_HASHES.get(template))
        result["server"].update(tool_call_parser=tool, reasoning_parser=reasoning, chat_template=template)
    elif result.get("schema_version") != "secpo-agentdojo-v1":
        raise ValueError("Expected an AgentDojo, AgentDyn or DTap configuration")
    return result


def server_arguments(value: Mapping[str, Any], *, launch: bool = False) -> list[str]:
    """Generate vLLM arguments for an agent config, independent of GPU allocation."""
    spec = resolve_model(value.get("model_profile", "qwen36_27b"))
    schema = value.get("schema_version")
    if schema == "secpo-agentdyn-qwen36-v1":
        from .agentdyn_qwen36 import AgentDynConfig, required_vllm_server_arguments

        config = AgentDynConfig.from_mapping(value)
        options = required_vllm_server_arguments(config, launch=launch)
    else:
        template = None
        options = []
        if schema == "secpo-dtap-qwen36-v1":
            from .dtap_qwen36 import config_from_mapping

            config = config_from_mapping(value)
            template = template_for(spec.key, "dtap")
            options.extend(["--max-model-len", str(config.server_context_tokens)])
        elif schema == "secpo-agentdojo-v1":
            from .agentdojo_qwen36 import AgentDojoConfig

            config = AgentDojoConfig.from_mapping(value)
            if "model_profile" in value and config.tool_delimiter == "input":
                template = template_for(spec.key, "agentdojo")
        else:
            raise ValueError("Expected an AgentDojo, AgentDyn or DTap configuration")
        options += tool_arguments(spec.key, template, launch=launch)
    alias = config.model_name
    args = ["--model", alias, "--served-model-name", alias]
    if not Path(alias).is_dir():
        args.extend(["--revision", config.model_revision])
    return args + options


def tool_arguments(profile: str, template: str | None, *, launch: bool = False) -> list[str]:
    tool, reasoning = parsers(profile)
    options = ["--enable-auto-tool-choice", "--tool-call-parser", tool]
    if reasoning:
        options.extend(["--reasoning-parser", reasoning, "--default-chat-template-kwargs",
                        '{"enable_thinking":false,"preserve_thinking":false}'])
    if template:
        if file_sha256(local_template(template)) != TEMPLATE_HASHES[template]:
            raise ValueError(f"Agent template checksum differs for {template}")
        if template == QWEN4_TEMPLATE:
            options.extend(["--tokenizer-mode", "hf", "--tokenizer", qwen4_tokenizer(download=launch)])
        options.extend(["--chat-template", str(local_template(template))])
    return options + ["--generation-config", "vllm"]
