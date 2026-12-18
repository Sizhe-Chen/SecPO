"""The benign-reference Security Preference Optimization objective.

The policy log-probabilities are computed on an attacked prompt, while the
reference log-probabilities are computed on its injection-free counterpart.
This module intentionally contains no model-specific code.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .constants import IGNORE_INDEX

_SOFTMAX_ELEMENTS = 1 << 26  # 256 MiB at float32


@dataclass(frozen=True)
class SecPOLossOutput:
    """Per-example values produced by :func:`secpo_loss`."""

    losses: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    logits: torch.Tensor


def sequence_logps(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Return each sequence's summed causal log-probability.

    ``labels`` must have the same batch and sequence dimensions as ``logits``.
    Positions equal to ``ignore_index`` are excluded. As usual for a causal
    language model, token ``t`` is scored by the logits at position ``t - 1``.

    Summed, rather than length-normalized, log-probabilities are used by the
    main SecPO experiments.
    """

    if logits.ndim != 3:
        raise ValueError(
            f"logits must have shape [batch, sequence, vocabulary], got "
            f"{tuple(logits.shape)}"
        )
    if labels.ndim != 2:
        raise ValueError(
            f"labels must have shape [batch, sequence], got {tuple(labels.shape)}"
        )
    if tuple(logits.shape[:2]) != tuple(labels.shape):
        raise ValueError(
            "logits and labels must have identical batch/sequence dimensions; "
            f"got {tuple(logits.shape[:2])} and {tuple(labels.shape)}"
        )
    if logits.shape[1] < 2:
        raise ValueError("sequences must contain at least two tokens")
    if not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor")

    batch, positions, ids = _response_indices(labels, ignore_index, logits.size(-1))
    selected = logits[batch, positions]
    return _sum_response(selected, ids, batch, positions, labels.shape)


def _response_indices(labels, ignore_index, vocabulary):
    # One small host transfer replaces several synchronizations for CUDA
    # nonzero, boolean indexing and bounds checks on every forward.
    targets = labels[:, 1:].cpu()
    mask = targets.ne(ignore_index)
    empty = ~mask.any(dim=1)
    if empty.any():
        rows = empty.nonzero().flatten().tolist()
        raise ValueError(f"each sequence must contain a scored token; empty rows: {rows}")
    batch, positions = mask.nonzero(as_tuple=True)
    ids = targets[batch, positions]
    if ((ids < 0) | (ids >= vocabulary)).any():
        raise ValueError("labels contain a token id outside the logits vocabulary")
    return batch, positions, ids


def _sum_response(logits, ids, batch, positions, shape):
    """Preserve the original sequence reduction order without a dense softmax."""
    targets = ids[:, None].to(logits.device, non_blocking=True)
    # Bound temporary vocabulary-sized tensors. Each token still uses the
    # same log_softmax, and sequence summation occurs only after concatenation.
    if logits.numel() > _SOFTMAX_ELEMENTS:
        scores = torch.cat([
            F.log_softmax(chunk, dim=-1).gather(1, target)
            for chunk, target in zip(logits.split(256), targets.split(256), strict=True)
        ])
    else:
        scores = F.log_softmax(logits, dim=-1).gather(1, targets)
    per_token = scores.new_zeros((shape[0], shape[1] - 1))
    per_token[batch, positions] = scores.flatten()
    return per_token.sum(dim=1)


def secpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
) -> SecPOLossOutput:
    """Compute the sigmoid SecPO loss and implicit rewards.

    The four arguments must contain one scalar log-probability per example.
    Reference tensors are moved to the policy tensor's device, but all shapes
    and dtypes otherwise remain under the caller's control.
    """

    tensors = (policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps)
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("all log-probability arguments must be torch tensors")
    shape = policy_chosen_logps.shape
    if any(value.shape != shape for value in tensors[1:]):
        raise ValueError(
            "all log-probability tensors must have the same shape; got "
            + ", ".join(str(tuple(value.shape)) for value in tensors)
        )
    if len(shape) != 1:
        raise ValueError(f"log-probability tensors must have shape [batch], got {tuple(shape)}")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError(f"beta must be finite and positive, got {beta!r}")

    chosen, rejected, ref_chosen, ref_rejected = (
        tensor.to(policy_chosen_logps.device) for tensor in tensors
    )
    logits = (chosen - rejected) - (ref_chosen - ref_rejected)
    return SecPOLossOutput(
        losses=-F.logsigmoid(beta * logits),
        chosen_rewards=beta * (chosen - ref_chosen).detach(),
        rejected_rewards=beta * (rejected - ref_rejected).detach(),
        logits=logits,
    )
