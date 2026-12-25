"""One more expert for a frozen mixture-of-experts block, in two kinds.

Each class takes the place of a decoder layer's `mlp` and keeps the original block inside, unchanged. A masked layer
calls that block directly, so with every new expert masked the model is the base model, bit for bit. SecPO's frozen
reference is computed that way.

New weights are float32 for the optimizer and are cast to the block's precision at use. The exported checkpoint
stores them in that precision too, so training and serving see the same numbers.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
import torch.nn.functional as F


def insert(tensor: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
    """Add one entry at the end of every expert group: `extra` holds one per group. Only Ling has more than one group."""
    return torch.cat([tensor.unflatten(0, (len(extra), -1)), extra.to(tensor.dtype)[:, None]], dim=1).flatten(0, 1)


def widen_rows(rows: torch.Tensor, groups: int, row: torch.Tensor | None) -> torch.Tensor:
    """A router's rows with `row` for a new expert at the very end, and rows of zeros for its companions."""
    row = rows.new_zeros(rows.shape[1]) if row is None else row
    return insert(rows, torch.cat([row.new_zeros(groups - 1, len(row)), row[None]]))


def widen_biases(biases: torch.Tensor, groups: int, *, open_last: bool) -> torch.Tensor:
    """The biases that Ling's router adds to its scores, which lie between 0 and 1.

    A new expert gets the median bias, so it competes like the others. Ten below the smallest bias, no token picks it.
    """
    extra = (biases.min() - 10).repeat(groups)
    if open_last:
        extra[-1] = biases.median()
    return insert(biases, extra)


def route(gate: nn.Module, row: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The block's own router with one more expert: (weights, picked experts, which of the picks are the new expert).

    This runs the model's own code on the rows that the exported checkpoint will hold, so both pick the same experts.
    Picks of the new expert are numbered 0. The others keep the numbers that they have in the original block.
    """
    groups = getattr(gate, "num_group", 1)
    wide = copy.copy(gate)
    wide._parameters, wide._buffers = {}, {}
    wide.weight = widen_rows(gate.weight, groups, row)
    wide.num_experts = len(wide.weight)
    if hasattr(gate, "e_score_correction_bias"):
        wide.e_score_correction_bias = widen_biases(gate.e_score_correction_bias, groups, open_last=True)
    _, weights, picked = type(gate).forward(wide, x)
    new = picked == wide.num_experts - 1
    return weights, (picked - picked // (wide.num_experts // groups)).masked_fill(new, 0), new


class SecurityExpert(nn.Module):
    """What both kinds share: an expert of the same shape as the block's own, silent until it is trained."""

    def __init__(self, block: nn.Module, architecture: type, seed: int, scale: float = 1.0) -> None:
        super().__init__()
        self.block, self.architecture, self.scale = block, architecture, scale
        self.masked = False
        own = block.experts
        # Gaussian input projections at the scale of the existing experts. The zero output projection plays
        # the part of LoRA's second factor: the new expert adds nothing at the start.
        spread = 1.0 if own.gate_up_proj.is_meta else own.gate_up_proj[:4].float().std().item()
        start = torch.randn(own.gate_up_proj.shape[1:], generator=torch.Generator().manual_seed(seed), device="cpu")
        self.gate_up_proj = nn.Parameter((start * spread).to(own.gate_up_proj.device))
        self.down_proj = nn.Parameter(torch.zeros(own.down_proj.shape[1:], device=own.down_proj.device))

    def expert(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = F.linear(x, self.gate_up_proj.to(x.dtype)).chunk(2, dim=-1)
        return F.linear(self.block.experts.act_fn(gate) * up, (self.scale * self.down_proj).to(x.dtype))


class RoutedExpert(SecurityExpert):
    """One more routed expert. It has a router row of its own and competes for one of the token's eight places.

    Nothing tells the router which tokens are untrusted. `calibrate` sets the row before training, because an expert
    that no token picks gets no gradient.
    """

    def __init__(self, block: nn.Module, architecture: type, seed: int) -> None:
        super().__init__(block, architecture, seed)
        rows = block.gate.weight
        self.router_row = nn.Parameter(torch.zeros(rows.shape[1], device=rows.device))
        self.counted = None  # which tokens of the running forward pass to count. The trainer sets it, and leaves out padding
        self.tokens = self.picks = 0  # the counted tokens since the last log, and those among them that picked this expert

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return route(self.block.gate, self.router_row, x)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.masked:
            return self.block(hidden_states)
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        weights, picked, new = self.route(x)
        if self.counted is not None:
            counted = self.counted.to(x.device)
            self.tokens, self.picks = self.tokens + counted.sum(), self.picks + (new.any(dim=-1) & counted).sum()
        # The original experts fill the other places. Where the new expert was picked, they get weight zero.
        output = self.block.experts(x, picked, weights.masked_fill(new, 0))
        # Running the expert on every token costs about 5% and keeps its gradient defined when no token picks it.
        own = self.expert(x) * weights.masked_fill(~new, 0).sum(dim=-1, keepdim=True)
        output = output + own.to(output.dtype) + self.architecture.beside(self.block, x)
        return output.reshape(hidden_states.shape)


class AlwaysOnExpert(SecurityExpert):
    """An expert that every token passes through, as strongly as `architecture.opening` says, times a fixed scale.

    Both factors have a place in a standard checkpoint: the first is a gate the model has anyway, the second goes into
    the expert's own weights.
    """

    def added(self, x: torch.Tensor) -> torch.Tensor:
        return self.architecture.opening(self.block, x) * self.expert(x)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = self.block(hidden_states)
        if self.masked:
            return output
        return output + self.added(hidden_states.reshape(-1, hidden_states.shape[-1])).reshape(hidden_states.shape)


EXPERTS = {"routed": RoutedExpert, "always_on": AlwaysOnExpert}
