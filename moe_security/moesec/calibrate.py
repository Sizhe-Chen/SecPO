"""Router rows for the routed experts: where training starts, and rows without any routing weight.

How often a new row wins cannot be set directly. Its rows are built from the direction u whose product with the
router's inputs is closest to one, which acts as a bias:

    starting row = mean of the block's rows + c u    with c such that `rate` of the tokens pick the expert
    inert row    = mean of the block's rows - s u    with s so large that its weight is zero

A standard checkpoint has the same number of experts in every layer. Layers without a trained expert get the inert row,
so that no token picks it. In Ling's router a very low bias does that for certain. There the inert row belongs to the
opener of the new group, in every layer: all tokens pick it, and none may notice. See `experts.extra_experts`.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
import torch.nn.functional as F

from .architectures import moe_layers
from .experts import RoutedExpert, route, widen

MARGIN = 60.0  # logits below the token's mean logit. exp(-60) is 1e-26 of the routing weight.
MAX_INERT_RATE = 0.001  # an inert expert outputs zero, so a token that gives it weight loses a part of its output
STEPS = 40  # halvings of the interval that holds c


def calibration_batch(collator: Any, records: list[Any], length: int = 512) -> dict[str, torch.Tensor]:
    """The start of what the policy reads in training: attacked prompts, each with both answers."""
    batch = collator(records)
    blocks = [{key: batch[f"policy_{answer}_{key}"][:, :length] for key in ("input_ids", "attention_mask")}
              for answer in ("chosen", "rejected")]
    width = max(block["input_ids"].size(1) for block in blocks)
    return {key: torch.cat([F.pad(block[key], (0, width - block[key].size(1))) for block in blocks])
            for key in ("input_ids", "attention_mask")}


def constant_direction(x: torch.Tensor) -> torch.Tensor:
    """The ridge solution of x u = 1 over all tokens."""
    gram = x.T @ x
    gram.diagonal().add_(1e-4 * gram.diagonal().mean())
    return torch.linalg.solve(gram, x.sum(dim=0))


def smallest(enough) -> float:
    """The smallest number for which `enough` is true, for a condition that stays true from there on."""
    low, high = -1.0, 1.0
    while not enough(high):
        if high > 1e6:
            return float("inf")
        low, high = high, 4 * high
    while low > -1e6 and enough(low):
        low, high = 4 * low, low
    for _ in range(STEPS):
        middle = (low + high) / 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    return high


def shift(rate_of, rate: float) -> float:
    """The c for which `rate` of the tokens pick the expert. It lies halfway to the next token, because on the edge itself rounding decides."""
    first = smallest(lambda c: rate_of(c) >= rate)
    if first == float("inf"):
        raise ValueError(f"no router row in this direction is picked by {rate:.2%} of the tokens. Lower start_rate")
    second = smallest(lambda c: rate_of(c) > rate_of(first))
    return first if second == float("inf") else (first + second) / 2


def _visit(mlp, args, *, index, mask, rate, start_from, rows, report) -> None:
    """Runs just before a layer's MoE block, on the block's real inputs."""
    tokens = args[0][mask.to(args[0].device)]
    gate = getattr(mlp, "block", mlp).gate
    x, weight = tokens.double(), gate.weight.double()
    direction = constant_direction(x)
    inert = (weight.mean(dim=0) - MARGIN / (x @ direction).min().clamp_min(0.25) * direction).float()
    rows[index] = inert.cpu()

    def rate_of(row: torch.Tensor) -> float:
        """The share of tokens that pick a new expert with this row."""
        return route(gate, row.float(), inert, tokens)[2].any(dim=-1).double().mean().item()

    if hasattr(gate, "e_score_correction_bias"):  # every token picks Ling's opener: more than a thousandth of the weight is too much
        _, weights, picked = type(gate).forward(widen(gate, inert, inert), tokens)
        share = weights.masked_fill(picked != gate.num_experts, 0).sum(dim=-1) / weights.sum(dim=-1)
        inert_rate = (share > 0.001).double().mean().item()
    else:
        share = torch.cat([x @ weight.T, (x @ inert.double())[:, None]], dim=-1).softmax(dim=-1)[:, -1]
        inert_rate = rate_of(inert)
    report[index] = {"tokens": len(tokens), "inert_rate": inert_rate, "inert_largest_weight": share.max().item()}

    if isinstance(mlp, RoutedExpert):
        mlp.inert_row.copy_(inert)
        start = weight.mean(dim=0)
        if start_from == "most_used":
            copied = gate(tokens)[2].flatten().bincount(minlength=gate.num_experts).argmax()
            start = weight[copied]
            mlp.gate_up_proj.copy_(mlp.block.experts.gate_up_proj[copied])
            mlp.down_proj.copy_(mlp.block.experts.down_proj[copied])
            report[index]["copied_expert"] = int(copied)
        mlp.router_row.copy_(start + shift(lambda c: rate_of(start + c * direction), rate) * direction)
        report[index]["start_rate"] = rate_of(mlp.router_row)


@torch.no_grad()
def calibrate(model: torch.nn.Module, batch: dict[str, torch.Tensor], *, rate: float | None = None,
              start_from: str = "zero") -> tuple[dict[int, torch.Tensor], dict[int, dict]]:
    """Set every starting row in one forward pass and return an inert row for every layer.

    A layer is set when the pass reaches it, so later layers are calibrated with the earlier experts at work.
    """
    blocks = {index: model.model.layers[index].mlp for index in moe_layers(model)}
    gate = next(getattr(mlp, "block", mlp).gate for mlp in blocks.values())
    rate = gate.top_k / gate.num_experts if rate is None else rate  # the average load of an existing expert
    rows, report = {}, {}
    shared = dict(mask=batch["attention_mask"].bool(), rate=rate, start_from=start_from, rows=rows, report=report)
    hooks = [mlp.register_forward_pre_hook(partial(_visit, index=index, **shared)) for index, mlp in blocks.items()]
    device = model.get_input_embeddings().weight.device
    try:
        model.model(**{key: value.to(device) for key, value in batch.items()}, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return rows, report
