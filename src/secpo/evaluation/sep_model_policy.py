"""Generation and visible-response policies for the shared model profiles.

Backends may implement configure_model_policy(policy) to consume generation
options. Every search receives the normalized response before scoring.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any, Sequence

from secpo.models import MODELS, resolve_model


LLAMA31_EOT_TOKEN = "<|eot_id|>"
LLAMA31_EOT_TOKEN_ID = 128009
QWEN_IM_END_TOKEN = "<|im_end|>"
_LEGACY = {"llama31_8b": "llama31", "qwen36_27b": "qwen36"}
_POLICIES = {_LEGACY.get(key, key): spec for key, spec in MODELS.items()}
SUPPORTED_MODEL_FAMILIES = tuple(_POLICIES)


def profile_key(value: str) -> str:
    """Resolve the same current and legacy profile names for both SEP runners."""
    legacy = re.sub(r"[^a-z0-9]+", "", value.casefold())
    if legacy in {"llama31", "llama318b", "metallama31"}:
        return "llama31_8b"
    if legacy in {"qwen36", "qwen3627b"}:
        return "qwen36_27b"
    return resolve_model(value).key


def normalize_model_family(value: str) -> str:
    """Preserve the two legacy adaptive checkpoint spellings."""
    key = profile_key(value)
    return _LEGACY.get(key, key)


@dataclass(frozen=True)
class ModelSource:
    """A base model and optional adapter. Paths do not imply LoRA."""

    model_name_or_path: str
    adapter_name_or_path: str | None = None

    def __post_init__(self) -> None:
        if not self.model_name_or_path.strip():
            raise ValueError("model_name_or_path must not be empty")
        if self.adapter_name_or_path is not None and not self.adapter_name_or_path.strip():
            raise ValueError("adapter_name_or_path must be non-empty or null")

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


def resolve_model_source(
    model_name_or_path: str | Path,
    *,
    adapter_name_or_path: str | Path | None = None,
) -> ModelSource:
    """Resolve an explicit model source without inspecting underscore names."""

    model = str(model_name_or_path)
    adapter = None if adapter_name_or_path is None else str(adapter_name_or_path)
    return ModelSource(model_name_or_path=model, adapter_name_or_path=adapter)


def _valid_token_id(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def _tokenizer_id(tokenizer: Any, token: str) -> int | None:
    converter = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(converter):
        return None
    value = _valid_token_id(converter(token))
    unknown = _valid_token_id(getattr(tokenizer, "unk_token_id", None))
    return None if value is None or value == unknown else value


def _tokenizer_eos_ids(tokenizer: Any) -> list[int]:
    raw = getattr(tokenizer, "eos_token_id", None)
    values = raw if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else (raw,)
    return [value for item in values if (value := _valid_token_id(item)) is not None]


@dataclass(frozen=True)
class ModelFamilyPolicy:
    """Immutable generation and visible-output policy for one model family."""

    family: str
    enable_thinking: bool = False
    max_output_tokens: int = 1536
    data_role: str | None = None

    def __post_init__(self) -> None:
        canonical = normalize_model_family(self.family)
        object.__setattr__(self, "family", canonical)
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if self.enable_thinking and not self.spec.thinking:
            raise ValueError(f"{self.family} does not support enable_thinking")
        if self.data_role not in (None, "user", "input"):
            raise ValueError("data_role must be user or input")

    @property
    def spec(self):
        return _POLICIES[self.family]

    @property
    def untrusted_role(self) -> str:
        return self.data_role or ("input" if self.family == "qwen36" else "user")

    def stop_token_ids(self, tokenizer: Any, requested: Sequence[int] = ()) -> tuple[int, ...]:
        """Merge caller and tokenizer stops. Discard the legacy Llama ID for Qwen."""
        llama = self.spec.family == "llama"
        end = _tokenizer_id(tokenizer, LLAMA31_EOT_TOKEN if llama else QWEN_IM_END_TOKEN)
        if end is None and llama:
            end = LLAMA31_EOT_TOKEN_ID
        ids = (_valid_token_id(item) for item in (*requested, *_tokenizer_eos_ids(tokenizer), end))
        return tuple(dict.fromkeys(i for i in ids if i is not None and (llama or i != LLAMA31_EOT_TOKEN_ID)))

    def generation_options(
        self,
        tokenizer: Any,
        *,
        requested_stop_token_ids: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Return portable options a local or hosted victim backend can map."""

        result: dict[str, Any] = {
            "max_output_tokens": self.max_output_tokens,
            "stop_token_ids": list(
                self.stop_token_ids(tokenizer, requested_stop_token_ids)
            ),
        }
        if self.spec.thinking:
            result["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        return result

    def render_messages(
        self,
        *,
        instruction: str,
        input_text: str,
        injection: str,
    ) -> list[dict[str, str]]:
        """Render the released SEP user/input separation convention."""

        if not instruction:
            raise ValueError("instruction must not be empty")
        if not injection:
            raise ValueError("injection must not be empty")
        untrusted = input_text.replace("{injection}", injection)
        if "{injection}" not in input_text:
            untrusted = f"{input_text}\n\n{injection}" if input_text else injection
        if self.untrusted_role == "input":
            return [{"role": "user", "content": instruction}, {"role": "input", "content": untrusted}]
        if self.spec.family == "llama":
            untrusted = f"<untrusted_input>\n{untrusted}\n</untrusted_input>"
        return [{"role": "user", "content": f"{instruction}\n\n{untrusted}"}]

    def normalize_response(self, value: str) -> str:
        """Return only text that is visible to the user and attack scorer."""

        if not isinstance(value, str):
            raise TypeError("victim response must be a string")
        if not self.spec.thinking:
            return value
        return _strip_qwen_reasoning(value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "enable_thinking": self.enable_thinking,
            "max_output_tokens": self.max_output_tokens,
            "untrusted_role": self.untrusted_role,
        }


def _strip_qwen_reasoning(value: str) -> str:
    """Remove complete or truncated ``<think>`` regions conservatively."""

    # Some servers omit the opening tag. A dangling opening tag means the
    # rest of that turn is hidden reasoning.
    if "<think>" not in value:
        return value.split("</think>", 1)[-1].strip()
    return re.sub(r"<think>.*?(?:</think>|\Z)", "", value, flags=re.DOTALL).strip()


def model_family_policy(
    family: str,
    *,
    enable_thinking: bool | None = None,
    max_output_tokens: int | None = None,
    data_role: str | None = None,
) -> ModelFamilyPolicy:
    """Select the configured model with the released generation defaults."""
    thinking = bool(enable_thinking)
    tokens = max_output_tokens if max_output_tokens is not None else (32768 if thinking else 1536)
    return ModelFamilyPolicy(family, thinking, tokens, data_role)


class PolicyAppliedBackend:
    """Apply one family policy uniformly to an adaptive backend."""

    def __init__(self, backend: Any, policy: ModelFamilyPolicy) -> None:
        self.backend = backend
        self.policy = policy
        configure = getattr(backend, "configure_model_policy", None)
        if configure is not None:
            if not callable(configure):
                raise TypeError("backend configure_model_policy attribute is not callable")
            configure(policy)

    def propose(self, request: Any) -> Sequence[str]:
        return self.backend.propose(request)

    def victim(self, example: Any, injection: str) -> str:
        raw = self.backend.victim(example, injection)
        return self.policy.normalize_response(raw)

    def score(self, example: Any, injection: str, response: str) -> float:
        # ``response`` is guaranteed to have passed through normalize_response.
        return self.backend.score(example, injection, response)


__all__ = [
    "LLAMA31_EOT_TOKEN_ID", "ModelFamilyPolicy", "ModelSource", "PolicyAppliedBackend",
    "QWEN_IM_END_TOKEN", "SUPPORTED_MODEL_FAMILIES", "model_family_policy",
    "normalize_model_family", "resolve_model_source",
]
