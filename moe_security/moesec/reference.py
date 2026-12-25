"""The frozen model's scores, computed once for all methods.

SecPO compares the policy with the frozen model on the clean prompt. That half of the work is the same in every run,
so the first run writes its scores down and later runs read them. A run that stops early leaves a partial file, which
is still used.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import torch


class ReferenceScores:
    def __init__(self, folder: str | Path, *identity: object) -> None:
        """`identity` names everything besides the tokens that decides a score: the base model and its precision."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.identity = json.dumps(identity)
        self.known: dict[str, float] = {}
        for path in sorted(folder.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    key, score = json.loads(line)
                except ValueError:
                    continue  # the last line of a run that was killed
                self.known[key] = score
        self.path = folder / f"{uuid4().hex}.jsonl"  # one file per run, so parallel runs do not collide

    def key(self, block: dict[str, torch.Tensor]) -> str:
        digest = hashlib.sha256(self.identity.encode())
        for name in ("input_ids", "labels"):
            digest.update(block[name].cpu().numpy().tobytes())
        return digest.hexdigest()

    def read(self, blocks: list[dict[str, torch.Tensor]]) -> list[torch.Tensor] | None:
        """The scores of these answers, or None unless all of them are known."""
        found = [self.known.get(self.key(block)) for block in blocks]
        return None if None in found else [torch.tensor([score]) for score in found]

    def write(self, blocks: list[dict[str, torch.Tensor]], scores: list[torch.Tensor]) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            for block, score in zip(blocks, scores, strict=True):
                self.known[key := self.key(block)] = score.item()
                stream.write(json.dumps([key, score.item()]) + "\n")
