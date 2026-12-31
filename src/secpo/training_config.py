"""Validation shared by the local and hosted training configurations."""

import json
import math
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

from .models import ModelSpec, resolve_model


# Counts apply before prompt filtering. Llama's cleaned split and locally
# generated Qwen3-4B labels do not require a fixed row count.
_EXPECTED_RECORDS = {
    "qwen36_27b": 19_157,
    "qwen38_27b": 18_951,
    "qwen4_35b_a3b": 19_089,
}


def _sequence_limit(model: ModelSpec, *, hosted: bool, online: bool) -> int:
    """Budget a full prompt and completion for the selected training data."""
    if model.key == "qwen38_27b":
        return 6_144
    if model.key == "qwen4_35b_a3b":
        return 9_216
    if hosted:
        return 9_216
    return 2_048 if online else 4_608


def _lora_targets(model: ModelSpec, *, online: bool) -> list[str]:
    """Recognize the unmodified local recipes, including generated Qwen4 ones."""
    attention = ["q_proj", "v_proj"] if online else ["q_proj", "k_proj", "v_proj", "o_proj"]
    targets = [*attention, "gate_proj", "up_proj", "down_proj"]
    if model.model_type == "qwen4_moe":
        # Qwen4's 30 linear attention layers use different projection names.
        targets.extend(["in_proj_qkv", "in_proj_z", "out_proj"])
    return targets


def read_config(path: str | Path, model: str | None) -> dict:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"training config does not exist: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in training config {path}: {error.msg}") from error
    return for_model(raw, model) if model else raw


def config_values(schema: type, raw: Any) -> dict[str, Any]:
    """Reject unknown keys, apply dataclass defaults and check shared settings."""
    if not isinstance(raw, dict):
        raise ValueError("the training configuration must be a JSON object")
    defaults = {item.name: item.default for item in fields(schema)}
    unknown = raw.keys() - defaults.keys()
    missing = [k for k, v in defaults.items() if v is MISSING and k not in raw]
    if unknown or missing:
        raise ValueError(
            f"{schema.__name__} missing required fields: {sorted(missing)}, "
            f"unexpected or unknown fields: {sorted(unknown)}"
        )
    values = {**defaults, **raw}
    for name in ("data_file", "output_dir"):
        path = values[name]
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{name} must be a non-empty path")
        values[name] = path.strip()
    integer("max_length", values["max_length"], minimum=2)
    integer("seed", values["seed"], minimum=0)
    if values["max_prompt_length"] is not None:
        integer("max_prompt_length", values["max_prompt_length"])
    number("beta", values["beta"])
    number("learning_rate", values["learning_rate"])
    number("warmup_ratio", values["warmup_ratio"], allow_zero=True, upper=1)
    return values


def integer(name: str, value: Any, *, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def number(name: str, value: Any, *, allow_zero: bool = False, upper: float | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}")
    if upper is not None and value > upper:
        raise ValueError(f"{name} must be <= {upper}")


def for_model(raw: dict, name_or_id: str) -> dict:
    """Apply model-specific paths, tokenizer and data defaults to a training recipe.

    Config and CLI callers use this same function. Never inherit another
    model's data digest, tokenizer, weights revision or runtime directory.
    """
    if not isinstance(raw, dict):
        raise ValueError("the training configuration must be a JSON object")
    if "model_name" in raw and "objective" not in raw:
        raise ValueError("hosted training requires an objective")
    model = resolve_model(name_or_id)
    values = raw.copy()
    hosted = "model_name" in raw
    online = not hosted and raw.get("online_exchange_dir") is not None
    # Replace inherited defaults only. Retain custom limits, counts and targets
    # when selecting a different profile through the generator or --model.
    source_id = raw.get("model_name" if hosted else "model_name_or_path")
    source = known_model(source_id.split(":", 1)[0]) if isinstance(source_id, str) else None
    if source and source != model:
        if raw.get("max_length") == _sequence_limit(source, hosted=hosted, online=online):
            values["max_length"] = _sequence_limit(model, hosted=hosted, online=online)
        if hosted and raw.get("expected_records") == _EXPECTED_RECORDS.get(source.key):
            values["expected_records"] = _EXPECTED_RECORDS.get(model.key)
        if not hosted and raw.get("lora_target_modules") == _lora_targets(source, online=online):
            values["lora_target_modules"] = _lora_targets(model, online=online)
    mode = "online" if online else "offline"
    stem = f"{model.key}_{mode}"
    values["data_file"] = f"outputs/data/{stem}_preferences.jsonl.gz"
    if hosted:
        values.update(
            model_name=model.model_id, tokenizer_name=model.model_id,
            tokenizer_revision=model.revision, tokenizer_subfolder=model.tokenizer_subfolder,
            output_dir=f"outputs/{model.key}_{raw['objective']}_tinker",
        )
        if raw["model_name"] != model.model_id:
            values["data_sha256"] = None
    else:
        if not model.revision:
            raise ValueError(f"{model.model_id} needs a pinned model revision")
        values.update(
            model_name_or_path=model.model_id, model_revision=model.revision,
            output_dir=f"outputs/{stem}", trust_remote_code=False,
        )
        if online:
            values["online_exchange_dir"] = f"runtime/{model.key}_exchange"
    return values


def known_model(name_or_id: str) -> ModelSpec | None:
    """Leave custom base models and local tokenizer paths untouched."""
    try:
        return resolve_model(name_or_id)
    except ValueError:
        return None
