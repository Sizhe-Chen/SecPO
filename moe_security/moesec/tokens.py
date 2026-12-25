"""DefensiveToken (arXiv 2507.07974): a few trained embeddings in front of the model's input.

The tokens take vocabulary rows that the model leaves unused. Training feeds their ids like any others, so Qwen4's
n-gram layer, which reads token ids, sees in training exactly what it sees when the checkpoint is served.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from secpo.constants import IGNORE_INDEX


def token_names(count: int) -> list[str]:
    # The agent templates escape "<|" in untrusted text, so an attacker cannot write these.
    return [f"<|defensive_token_{index}|>" for index in range(count)]


def add_to_tokenizer(tokenizer: Any, count: int) -> list[int]:
    """Register the tokens and return their ids, which must be consecutive."""
    names = token_names(count)
    tokenizer.add_tokens(names, special_tokens=True)
    ids = tokenizer.convert_tokens_to_ids(names)
    if ids != list(range(ids[0], ids[0] + count)):
        raise ValueError(f"the tokenizer gave the defensive tokens the ids {ids}")
    return ids


class DefensiveTokens(nn.Module):
    """The model's embedding table with a few unused rows replaced by trained vectors."""

    def __init__(self, table: nn.Embedding, ids: list[int], seed: int) -> None:
        super().__init__()
        if ids[-1] >= table.num_embeddings:
            raise ValueError(f"the model has {table.num_embeddings} embedding rows and no free one for id {ids[-1]}")
        self.table = table
        self.first = ids[0]
        start = torch.randn(len(ids), table.embedding_dim, generator=torch.Generator().manual_seed(seed), device="cpu")
        self.vectors = nn.Parameter(start.to(table.weight.device))

    @property
    def weight(self) -> torch.Tensor:
        return self.table.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        output = self.table(input_ids)
        index = input_ids - self.first
        trained = (index >= 0) & (index < len(self.vectors))
        rows = self.vectors.to(output.dtype)[index.clamp(0, len(self.vectors) - 1)]
        return torch.where(trained[..., None], rows, output)


@dataclass
class PrependTokens:
    """SecPO's collator with the tokens in front of what the policy reads. The reference reads its prompt unchanged."""

    collator: Any
    ids: list[int]

    def __call__(self, features: list[Any]) -> dict[str, torch.Tensor]:
        batch = self.collator(features)
        for name in ("policy_chosen", "policy_rejected"):
            front = torch.tensor(self.ids).expand(len(batch[f"{name}_input_ids"]), -1)
            for key, value in (("input_ids", front), ("attention_mask", torch.ones_like(front)),
                               ("labels", torch.full_like(front, IGNORE_INDEX))):
                batch[f"{name}_{key}"] = torch.cat([value, batch[f"{name}_{key}"]], dim=1)
        return batch
