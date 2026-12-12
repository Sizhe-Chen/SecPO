"""Reduce per-token log-probabilities from Tinker and apply the SecPO loss."""

from __future__ import annotations

from collections.abc import Sequence
import math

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
    sizes = {
        len(policy_token_logprobs),
        len(reference_token_logprobs),
        len(policy_weights),
        len(reference_weights),
    }
    if len(sizes) != 1:
        raise ValueError("logprob and weight collections must have equal lengths")
    count = len(policy_token_logprobs)
    if count == 0 or count % 2:
        raise ValueError("expected a non-empty even number of chosen/rejected sequences")

    policy = [
        _sequence_sum(values, weights, label=f"policy[{index}]")
        for index, (values, weights) in enumerate(zip(policy_token_logprobs, policy_weights))
    ]
    reference = [
        _sequence_sum(values.detach(), weights, label=f"reference[{index}]")
        for index, (values, weights) in enumerate(zip(reference_token_logprobs, reference_weights))
    ]
    output = secpo_loss(
        torch.stack(policy[0::2]),
        torch.stack(policy[1::2]),
        torch.stack(reference[0::2]),
        torch.stack(reference[1::2]),
        beta=beta,
    )
    loss = output.losses.mean()
    metrics = {
        "loss": float(loss.detach().item()),
        "accuracy": float((output.logits > 0).float().mean().item()),
        "margin": float((output.chosen_rewards - output.rejected_rewards).mean().item()),
        "chosen_reward": float(output.chosen_rewards.mean().item()),
        "rejected_reward": float(output.rejected_rewards.mean().item()),
    }
    return loss, metrics
