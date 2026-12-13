"""Strict JSON configuration for SecPO and DPO training on Tinker."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
import json
import math
from pathlib import Path
import re
from typing import Any


OBJECTIVES = ("secpo", "dpo")
LR_SCHEDULES = ("linear", "cosine", "constant")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class TinkerTrainingConfig:
    """One LoRA preference-optimization run on Tinker.

    ``objective`` selects what the frozen reference model scores:

    * ``secpo``: the clean prompt (benign-reference SecPO).
    * ``dpo``: the attacked prompt, i.e. standard DPO as used by MetaSecAlign.

    The policy always scores the attacked prompt.
    """

    model_name: str
    tokenizer_name: str | None
    tokenizer_revision: str | None
    tokenizer_subfolder: str | None
    objective: str
    data_file: str
    data_sha256: str | None
    expected_records: int | None
    output_dir: str
    beta: float
    max_length: int
    max_prompt_length: int | None
    append_eos: bool
    learning_rate: float
    num_epochs: int
    batch_size: int
    warmup_ratio: float
    lr_scheduler_type: str
    lora_rank: int
    train_mlp: bool
    train_attn: bool
    train_unembed: bool
    seed: int
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    weight_decay: float
    grad_clip_norm: float
    save_every: int = 0
    checkpoint_ttl_seconds: int | None = None
    max_steps: int | None = None

    @property
    def is_dpo(self) -> bool:
        return self.objective == "dpo"

    @property
    def huggingface_tokenizer(self) -> str:
        """Tokenizer repository; Tinker context suffixes such as ``:peft:262144`` are dropped."""

        return self.tokenizer_name or self.model_name.partition(":")[0]


_FIELDS = {field.name for field in fields(TinkerTrainingConfig)}
_REQUIRED = {
    field.name for field in fields(TinkerTrainingConfig) if field.default is MISSING
}


def _model_id(name: str, value: Any, *, allow_suffix: bool) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    value = value.strip()
    base, _, suffix = value.partition(":")
    if suffix and not allow_suffix:
        raise ValueError(f"{name} must be a Hugging Face 'organization/name' id")
    if len(base.split("/")) != 2 or not all(base.split("/")) or base.startswith((".", "~")):
        raise ValueError(f"{name} must use the 'organization/name' form")
    return value


def _integer(name: str, value: Any, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(
    name: str,
    value: Any,
    *,
    lower: float,
    upper: float | None = None,
    lower_inclusive: bool = False,
    upper_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    ok = math.isfinite(result) and (result >= lower if lower_inclusive else result > lower)
    if upper is not None:
        ok = ok and (result <= upper if upper_inclusive else result < upper)
    if not ok:
        raise ValueError(f"{name} is outside its allowed range")
    return result


def parse_tinker_config(raw: Any) -> TinkerTrainingConfig:
    """Validate a decoded configuration without importing the Tinker SDK."""

    if not isinstance(raw, dict):
        raise ValueError("Tinker training config must be a JSON object")
    missing = _REQUIRED - set(raw)
    unexpected = set(raw) - _FIELDS
    if missing or unexpected:
        raise ValueError(
            f"Tinker training config fields differ: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    values = dict(raw)
    values["model_name"] = _model_id("model_name", values["model_name"], allow_suffix=True)
    if values["tokenizer_name"] is not None:
        values["tokenizer_name"] = _model_id(
            "tokenizer_name", values["tokenizer_name"], allow_suffix=False
        )
    revision = values["tokenizer_revision"]
    if revision is not None and (not isinstance(revision, str) or not _COMMIT.fullmatch(revision)):
        raise ValueError("tokenizer_revision must be null or a 40-character commit hash")
    subfolder = values["tokenizer_subfolder"]
    if subfolder is not None and (
        not isinstance(subfolder, str)
        or not subfolder.strip()
        or subfolder.startswith("/")
        or ".." in Path(subfolder).parts
    ):
        raise ValueError("tokenizer_subfolder must be null or a relative repository folder")
    if values["objective"] not in OBJECTIVES:
        raise ValueError(f"objective must be one of {list(OBJECTIVES)}")
    for name in ("data_file", "output_dir"):
        if not isinstance(values[name], str) or not values[name].strip():
            raise ValueError(f"{name} must be a non-empty path")
        values[name] = values[name].strip()
    digest = values["data_sha256"]
    if digest is not None and (not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
        raise ValueError("data_sha256 must be null or a lowercase SHA-256 digest")

    for name in ("num_epochs", "batch_size", "lora_rank"):
        _integer(name, values[name], minimum=1)
    _integer("max_length", values["max_length"], minimum=2)
    _integer("seed", values["seed"], minimum=0)
    _integer("save_every", values["save_every"], minimum=0)
    for name in ("expected_records", "max_prompt_length", "checkpoint_ttl_seconds", "max_steps"):
        if values[name] is not None:
            _integer(name, values[name], minimum=1)
    if values["max_prompt_length"] is not None and values["max_prompt_length"] >= values["max_length"]:
        raise ValueError("max_prompt_length must be smaller than max_length")

    _number("beta", values["beta"], lower=0.0)
    _number("learning_rate", values["learning_rate"], lower=0.0)
    _number("warmup_ratio", values["warmup_ratio"], lower=0.0, upper=1.0, lower_inclusive=True)
    for name in ("adam_beta1", "adam_beta2"):
        _number(name, values[name], lower=0.0, upper=1.0, lower_inclusive=True, upper_inclusive=False)
    _number("adam_eps", values["adam_eps"], lower=0.0)
    _number("weight_decay", values["weight_decay"], lower=0.0, lower_inclusive=True)
    _number("grad_clip_norm", values["grad_clip_norm"], lower=0.0, lower_inclusive=True)
    if values["lr_scheduler_type"] not in LR_SCHEDULES:
        raise ValueError(f"lr_scheduler_type must be one of {list(LR_SCHEDULES)}")
    for name in ("append_eos", "train_mlp", "train_attn", "train_unembed"):
        if type(values[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if not (values["train_mlp"] or values["train_attn"] or values["train_unembed"]):
        raise ValueError("at least one LoRA layer group must be trainable")
    return TinkerTrainingConfig(**values)


def load_tinker_config(path: str | Path) -> TinkerTrainingConfig:
    """Load and validate a JSON configuration file."""

    source = Path(path).expanduser()
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid Tinker training JSON in {source}: {error.msg}") from error
    return parse_tinker_config(raw)
