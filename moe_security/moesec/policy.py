"""Turn a frozen base model into a trainable policy, and save or restore only what was trained."""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
from typing import Any

from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import load_file, save_file
import torch

from . import architectures
from .config import Method
from .experts import EXPERTS, RoutedExpert, SecurityExpert
from .tokens import DefensiveTokens

WEIGHTS = "security_weights.safetensors"
DESCRIPTION = "security.json"


@contextmanager
def masked(model: torch.nn.Module):
    """Switch every added expert off. What is left is the base model."""
    experts = [module for module in model.modules() if isinstance(module, SecurityExpert)]
    before = [expert.masked for expert in experts]
    for expert in experts:
        expert.masked = True
    try:
        yield
    finally:
        for expert, state in zip(experts, before, strict=True):
            expert.masked = state


def attach(model: torch.nn.Module, method: Method, *, layers: tuple[int, ...] = (), token_ids: list[int] | None = None,
           seed: int = 42) -> torch.nn.Module:
    """Add the method's trainable weights to a frozen model.

    The result has PEFT's `disable_adapter()`, which is all SecPO's trainer needs to score its reference.
    """
    model.requires_grad_(False)
    architecture = architectures.of(model.config)
    if method.kind == "lora":
        experts = dict.fromkeys(architectures.LORA_EXPERTS, method.expert_rank) if method.expert_rank else {}
        return get_peft_model(model, LoraConfig(
            r=method.rank, lora_alpha=method.alpha, lora_dropout=method.dropout, bias="none",
            task_type=TaskType.CAUSAL_LM, target_modules=list(architecture.lora_targets), target_parameters=list(experts) or None,
            rank_pattern=experts,
            alpha_pattern={name: method.alpha * rank / method.rank for name, rank in experts.items()}))
    if method.kind == "defensive_token":
        model.set_input_embeddings(DefensiveTokens(model.get_input_embeddings(), token_ids, seed))
    else:
        options = {"scale": method.scale} if method.kind == "always_on" else {}
        for index in layers:
            layer = model.model.layers[index]
            # The seed belongs to the layer, so an expert starts the same whichever other layers have one.
            layer.mlp = EXPERTS[method.kind](layer.mlp, architecture, seed=1000 * seed + index, **options)
    model.disable_adapter = partial(masked, model)
    model.inert_rows = {}
    return model


def trained_weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The trainable tensors under short names, and the inert router rows that an export needs."""
    state = {name.removeprefix("model.").replace(".mlp.", "."): value.detach().cpu().contiguous()
             for name, value in model.named_parameters() if value.requires_grad}
    return state | {f"inert_rows.{index}": row for index, row in model.inert_rows.items()}


def save_policy(model: torch.nn.Module, folder: str | Path, description: dict[str, Any]) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(model, PeftModel):
        model.save_pretrained(folder, save_embedding_layers=False)  # else PEFT reads the base model's config from the Hub
    else:
        save_file(trained_weights(model), folder / WEIGHTS, metadata={"format": "pt"})
    (folder / DESCRIPTION).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")


def load_policy(model: torch.nn.Module, folder: str | Path) -> None:
    """Restore the weights that `save_policy` wrote into a policy with the same method and layers."""
    saved = load_file(Path(folder) / WEIGHTS)
    model.inert_rows = {int(name.rpartition(".")[2]): saved.pop(name) for name in list(saved)
                        if name.startswith("inert_rows.")}
    current = {name.removeprefix("model.").replace(".mlp.", "."): value
               for name, value in model.named_parameters() if value.requires_grad}
    if current.keys() != saved.keys():
        raise ValueError(f"{folder} belongs to another method or other layers: "
                         f"{sorted(current.keys() ^ saved.keys())[:4]}")
    with torch.no_grad():
        for name, value in current.items():
            value.copy_(saved[name])
        for index, row in model.inert_rows.items():
            if isinstance(mlp := model.model.layers[index].mlp, RoutedExpert):
                mlp.inert_row.copy_(row)


def count_trainable(model: torch.nn.Module) -> int:
    return sum(value.numel() for value in model.parameters() if value.requires_grad)
