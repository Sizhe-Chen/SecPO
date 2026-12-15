"""Deterministic, balanced single-coordinate GCG proposal sampling."""
from __future__ import annotations

import torch


def sample_candidates(current_ids, choices, count, *, generator):
    """Return proposals with at most one changed coordinate in each row.

    Coordinate permutations keep every suffix position eligible even when the
    number of scored candidates is smaller than the suffix length. Each full
    block of ``length`` proposals covers all coordinates once. Random draws
    stay on the CPU so the same seed works for CPU and CUDA suffix tensors.
    """
    if current_ids.ndim != 1 or choices.ndim != 2:
        raise ValueError("Expected one suffix vector and a matrix of token choices")
    length = len(current_ids)
    if length < 1 or choices.shape[0] != length or choices.shape[1] < 1 or count < 1:
        raise ValueError("Proposal count, suffix length, and token choices must be positive and aligned")
    positions = torch.cat([
        torch.randperm(length, generator=generator)
        for _ in range((count + length - 1) // length)
    ])[:count]
    ranks = torch.randint(choices.shape[1], (count,), generator=generator)
    picked = choices.detach().cpu()[positions, ranks]
    rows = current_ids.unsqueeze(0).repeat(count, 1)
    rows[torch.arange(count, device=rows.device), positions.to(rows.device)] = picked.to(rows.device)
    return rows
