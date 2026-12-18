"""Reduce per-token log-probabilities from Tinker and apply the SecPO loss."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from secpo.loss import secpo_loss


def _sequence_sum(
    logprobs: torch.Tensor,
    weights: Sequence[float] | torch.Tensor,
    *,
    label: str,
) -> torch.Tensor:
    if not isinstance(logprobs, torch.Tensor) or logprobs.ndim != 1:
        raise ValueError(f"{label} logprobs must be a 1-D torch tensor")
    # Our CPU callback receives the contiguous suffix masks from _shifted.
    # Validate that exact pattern before skipping the general tensor checks.
    if type(weights) is tuple and logprobs.device.type == "cpu" and len(weights) == logprobs.numel():
        prompt = weights.count(0.0)
        if prompt < len(weights) and weights == (0.0,) * prompt + (1.0,) * (len(weights) - prompt):
            mask = torch.ones_like(logprobs)
            mask[:prompt] = 0
            return torch.dot(logprobs, mask)
    mask = torch.as_tensor(weights, dtype=logprobs.dtype, device=logprobs.device)
    if mask.shape != logprobs.shape:
        raise ValueError(f"{label} weights must match logprobs shape {tuple(logprobs.shape)}")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError(f"{label} weights must contain only 0 or 1")
    if not torch.any(mask == 1):
        raise ValueError(f"{label} weights must score at least one response token")
    return torch.dot(logprobs, mask)


def compute_preference_loss(
    policy_token_logprobs: Sequence[torch.Tensor],
    reference_token_logprobs: Sequence[torch.Tensor],
    policy_weights: Sequence[Sequence[float] | torch.Tensor],
    reference_weights: Sequence[Sequence[float] | torch.Tensor],
    *,
    beta: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sum response-token log-probabilities and compute the batch loss.

    Sequences alternate ``chosen, rejected`` for each pair. With clean-prompt
    reference sequences this is SecPO; with attacked-prompt reference sequences
    the same expression is standard DPO.
    """

    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    count = len(policy_token_logprobs)
    if not count == len(reference_token_logprobs) == len(policy_weights) == len(reference_weights):
        raise ValueError("logprob and weight collections must have equal lengths")
    if count == 0 or count % 2:
        raise ValueError("expected a non-empty even number of chosen/rejected sequences")

    def sums(scores, masks, label):
        values = [
            _sequence_sum(v, w, label=f"{label}[{i}]")
            for i, (v, w) in enumerate(zip(scores, masks, strict=True))
        ]
        # Stack the two roles separately to keep signed-zero gradients stable.
        return torch.stack(values[::2]), torch.stack(values[1::2])

    policy = sums(policy_token_logprobs, policy_weights, "policy")
    with torch.no_grad():
        reference = sums(reference_token_logprobs, reference_weights, "reference")
    output = secpo_loss(*policy, *reference, beta=beta)
    loss = output.losses.mean()
    metrics = {
        "loss": float(loss.detach().item()),
        "accuracy": float((output.logits > 0).float().mean().item()),
        "margin": float((output.chosen_rewards - output.rejected_rewards).mean().item()),
        "chosen_reward": float(output.chosen_rewards.mean().item()),
        "rejected_reward": float(output.rejected_rewards.mean().item()),
    }
    return loss, metrics
