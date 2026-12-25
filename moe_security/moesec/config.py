"""One JSON file per model: the recipe every method shares, then the methods side by side."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from typing import Any

from secpo.training_config import config_values, integer, number

KINDS = ("lora", "defensive_token", "routed", "always_on")


@dataclass(frozen=True)
class Recipe:
    """Settings shared by all methods. Names, meaning and checks follow secpo.training_cli."""

    model_name_or_path: str
    model_revision: str
    data_file: str
    output_dir: str
    beta: float
    max_length: int
    max_prompt_length: int
    learning_rate: float
    num_train_epochs: float
    gradient_accumulation_steps: int  # pairs per optimizer step
    warmup_ratio: float
    per_device_train_batch_size: int = 1  # the trainer batches the two answers of a pair, not several pairs
    seed: int = 42
    data_seed: int | None = None
    max_steps: int = -1
    bf16: bool = True
    torch_dtype: str = "bfloat16"
    batch_pairs: bool = True
    reference_dir: str | None = None  # shared by all runs on the same base model
    gradient_checkpointing: bool = True
    gradient_checkpointing_use_reentrant: bool = False
    optim: str = "adamw_torch"
    lr_scheduler_type: str = "linear"
    max_grad_norm: float = 1.0
    logging_steps: int = 1
    save_strategy: str = "steps"
    save_steps: int = 100
    dataloader_drop_last: bool = False
    ddp_find_unused_parameters: bool = False
    append_eos: bool = False
    attn_implementation: str = "sdpa"
    use_cpu: bool = False
    trust_remote_code: bool = False


@dataclass(frozen=True)
class Method:
    """What is trained. Every method sees the same pairs, objective, schedule and number of updates."""

    kind: str
    learning_rate: float | None = None  # replaces the shared rate
    # routed and always_on
    layers: Any = "all"  # "all", "one" (name it with --layer) or a list of decoder layers
    scale: float = 1.0  # always_on: a fixed factor on the expert's output. A smaller one takes smaller steps
    start_rate: float | None = None  # routed: share of tokens that pick the expert before training
    start_from: str = "zero"  # routed: "zero" output, or a copy of each layer's "most_used" expert
    calibration_pairs: int = 32
    # lora
    rank: int = 64
    alpha: float = 8
    dropout: float = 0.1
    expert_rank: int = 0  # LoRA of this rank on every routed expert too, with the same alpha / rank and no dropout
    # defensive_token
    tokens: int = 5

    def check(self, name: str) -> "Method":
        if self.kind not in KINDS:
            raise ValueError(f"{name}: kind must be one of {', '.join(KINDS)}")
        if self.learning_rate is not None:
            number(f"{name}.learning_rate", self.learning_rate)
        if self.start_rate is not None:
            number(f"{name}.start_rate", self.start_rate, upper=1)
        for field in ("rank", "tokens", "calibration_pairs"):
            integer(f"{name}.{field}", getattr(self, field))
        integer(f"{name}.expert_rank", self.expert_rank, minimum=0)
        if self.expert_rank and self.dropout:
            raise ValueError(f"{name}: PEFT supports LoRA on routed experts only with dropout 0")
        for field in ("alpha", "scale"):
            number(f"{name}.{field}", getattr(self, field))
        if self.scale != 1 and self.kind != "always_on":
            raise ValueError(f"{name}: scale belongs to always-on experts")
        number(f"{name}.dropout", self.dropout, allow_zero=True, upper=1)
        if self.start_from not in ("zero", "most_used"):
            raise ValueError(f"{name}: start_from must be 'zero' or 'most_used'")
        if self.layers not in ("all", "one") and not (
                isinstance(self.layers, (list, tuple)) and self.layers and all(type(i) is int for i in self.layers)):
            raise ValueError(f"{name}: layers must be 'all', 'one' or a list of layer numbers")
        if self.layers != "all" and self.kind not in ("routed", "always_on"):
            raise ValueError(f"{name}: only new experts can be confined to some layers")
        return self

    def choose_layers(self, available: list[int], layer: int | None = None) -> tuple[int, ...]:
        """The decoder layers that get an expert, among those with experts of their own. Empty for the other methods."""
        if self.layers != "one" and layer is not None:
            raise ValueError("--layer belongs to the one-layer methods")
        if self.kind not in ("routed", "always_on"):
            return ()
        if self.layers == "one" and layer is None:
            raise ValueError("this method trains one layer. Name it with --layer (rank-layers finds it)")
        chosen = available if self.layers == "all" else [layer] if self.layers == "one" else self.layers
        if missing := sorted(set(chosen) - set(available)):
            raise ValueError(f"no experts in layers {missing}. Choose from {min(available)} to {max(available)}")
        return tuple(sorted(set(chosen)))


def load(path: str | Path, method: str) -> tuple[Recipe, Method]:
    """Read one method. The output folder and the learning rate become the method's own."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(raw) != {"training", "methods"}:
        raise ValueError(f"{path} must have exactly the sections 'training' and 'methods'")
    if method not in raw["methods"]:
        raise ValueError(f"unknown method {method!r}. Choose from: {', '.join(raw['methods'])}")
    unknown = set(raw["methods"][method]) - {field.name for field in fields(Method)}
    if unknown:
        raise ValueError(f"{method}: unknown settings {sorted(unknown)}")
    chosen = Method(**raw["methods"][method]).check(method)
    recipe = Recipe(**config_values(Recipe, raw["training"]))
    for field in ("gradient_accumulation_steps", "logging_steps", "save_steps"):
        integer(field, getattr(recipe, field))
    if recipe.per_device_train_batch_size != 1:
        raise ValueError("per_device_train_batch_size must be 1. Set gradient_accumulation_steps instead.")
    if recipe.save_strategy not in ("no", "steps", "epoch"):
        raise ValueError("save_strategy must be 'no', 'steps' or 'epoch'")
    if recipe.torch_dtype not in ("bfloat16", "float32"):
        raise ValueError("torch_dtype must be 'bfloat16' or 'float32'")
    return replace(recipe, output_dir=str(Path(recipe.output_dir) / method),
                   learning_rate=chosen.learning_rate or recipe.learning_rate), chosen


def method_names(path: str | Path) -> list[str]:
    return list(json.loads(Path(path).read_text(encoding="utf-8"))["methods"])
