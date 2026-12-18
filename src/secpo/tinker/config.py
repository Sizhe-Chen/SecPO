"""Strict JSON configuration for SecPO and DPO training on Tinker."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from secpo.training_config import config_values, for_model, integer, number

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


def parse_tinker_config(raw: Any) -> TinkerTrainingConfig:
    """Validate a decoded configuration without importing the Tinker SDK."""

    values = config_values(TinkerTrainingConfig, raw)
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
    digest = values["data_sha256"]
    if digest is not None and (not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
        raise ValueError("data_sha256 must be null or a lowercase SHA-256 digest")

    for name in ("num_epochs", "batch_size", "lora_rank"):
        integer(name, values[name])
    integer("save_every", values["save_every"], minimum=0)
    for name in ("expected_records", "checkpoint_ttl_seconds", "max_steps"):
        if values[name] is not None:
            integer(name, values[name])
    if values["max_prompt_length"] is not None and values["max_prompt_length"] >= values["max_length"]:
        raise ValueError("max_prompt_length must be smaller than max_length")
    for name in ("adam_beta1", "adam_beta2"):
        number(name, values[name], allow_zero=True)
        if values[name] >= 1:
            raise ValueError(f"{name} must be < 1")
    number("adam_eps", values["adam_eps"])
    for name in ("weight_decay", "grad_clip_norm"):
        number(name, values[name], allow_zero=True)
    if values["lr_scheduler_type"] not in LR_SCHEDULES:
        raise ValueError(f"lr_scheduler_type must be one of {list(LR_SCHEDULES)}")
    for name in ("append_eos", "train_mlp", "train_attn", "train_unembed"):
        if type(values[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if not (values["train_mlp"] or values["train_attn"] or values["train_unembed"]):
        raise ValueError("at least one LoRA layer group must be trainable")
    return TinkerTrainingConfig(**values)


def load_tinker_config(path: str | Path, *, model: str | None = None) -> TinkerTrainingConfig:
    """Load and validate a JSON configuration file."""

    source = Path(path).expanduser()
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid Tinker training JSON in {source}: {error.msg}") from error
    return parse_tinker_config(for_model(raw, model) if model else raw)
