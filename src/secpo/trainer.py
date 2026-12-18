"""Hugging Face Trainer implementation of benign-reference SecPO."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any
from itertools import product

import torch
from torch.nn.functional import pad
from transformers import Trainer

from .constants import IGNORE_INDEX
from .loss import SecPOLossOutput, _response_indices, _sum_response, secpo_loss, sequence_logps


_FORWARD_NAMES = (
    "policy_chosen",
    "policy_rejected",
    "reference_chosen",
    "reference_rejected",
)


_INPUTS = ("input_ids", "attention_mask", "labels")
_REQUIRED = {f"{block}_{key}" for block, key in product(_FORWARD_NAMES, _INPUTS)}


def _supports_positions(model: torch.nn.Module) -> bool:
    """Only opt in for known HF heads that accept tensor-valued logits_to_keep."""
    # Never bypass distributed wrappers or adapter hooks for the forward pass.
    base = getattr(model, "module", model)
    if type(base).__module__.startswith("peft."):
        base = base.get_base_model()
    return (type(base).__module__, type(base).__name__) in {
        ("transformers.models.llama.modeling_llama", "LlamaForCausalLM"),
        ("transformers.models.qwen3.modeling_qwen3", "Qwen3ForCausalLM"),
        ("transformers.models.qwen4_moe.modeling_qwen4_moe", "Qwen4MoeForCausalLM"),
        ("transformers.models.qwen4_moe.modeling_qwen4_moe", "Qwen4MoeForConditionalGeneration"),
        ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5ForCausalLM"),
        ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5ForConditionalGeneration"),
    }


def model_sequence_logps(
    model: torch.nn.Module,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Run a causal-LM forward pass and sum response-token log-probabilities."""

    args = dict(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    # Only columns predicting a response token in at least one row need
    # vocabulary projection. Positions index the unshifted hidden states.
    if (labels.shape == input_ids.shape and labels.ndim == 2 and labels.size(0)
            and labels.size(1) >= 2 and _supports_positions(model)):
        head = getattr(model, "module", model).get_output_embeddings()
        batch, positions, ids = _response_indices(labels, IGNORE_INDEX, head.out_features)
        columns, inverse = positions.unique(return_inverse=True)
        logits = model(**args, logits_to_keep=columns.to(input_ids.device, non_blocking=True)).logits
        selected = logits[0] if labels.size(0) == 1 else logits[batch, inverse]
        return _sum_response(selected, ids, batch, positions, labels.shape)

    outputs = model(**args)
    if not hasattr(outputs, "logits"):
        raise TypeError("the causal language model output must expose a logits tensor")
    return sequence_logps(outputs.logits, labels)


def _adapter_disabled_context(model: torch.nn.Module) -> AbstractContextManager[Any]:
    """Find PEFT's adapter context through common distributed wrappers."""

    candidate: Any = model
    visited: set[int] = set()
    while candidate is not None and id(candidate) not in visited:
        visited.add(id(candidate))
        disable_adapter = getattr(candidate, "disable_adapter", None)
        if callable(disable_adapter):
            return disable_adapter()
        candidate = getattr(candidate, "module", None)
    raise TypeError(
        "SecPO requires a PEFT model exposing the disable_adapter() context manager"
    )


class SecPOTrainer(Trainer):
    """Train a PEFT policy against its clean-prompt, adapter-free reference.

    Policy forwards use the attacked prompt tensors. Reference forwards use
    separate clean-prompt tensors while the policy adapter is disabled. The
    same base weights therefore serve as the frozen reference without a second
    model copy.
    """

    def __init__(self, *args: Any, beta: float = 0.1, batch_pairs: bool = False, **kwargs: Any) -> None:
        if not isinstance(beta, (int, float)) or isinstance(beta, bool) or beta <= 0:
            raise ValueError(f"beta must be positive, got {beta!r}")
        self.beta = float(beta)
        self.batch_pairs = batch_pairs
        super().__init__(*args, **kwargs)

    @staticmethod
    def _validate_inputs(inputs: dict[str, Any]) -> None:
        missing = _REQUIRED - inputs.keys()
        if missing:
            raise ValueError(f"SecPO batch is missing tensors: {sorted(missing)}")
        unexpected = inputs.keys() - _REQUIRED
        if unexpected:
            raise ValueError(f"SecPO batch has unexpected entries: {sorted(unexpected)}")
        for name in _REQUIRED:
            if not isinstance(inputs[name], torch.Tensor):
                raise TypeError(f"SecPO batch entry {name!r} must be a torch tensor")

    def _score_pair(self, model, inputs, names):
        """Score each answer against its own context, optionally in a single forward."""
        blocks = [{key: inputs[f"{name}_{key}"] for key in _INPUTS} for name in names]
        if not getattr(self, "batch_pairs", False):
            return [model_sequence_logps(model, **block) for block in blocks]

        # Preserve each answer's original left truncation and pad only on the right.
        # Concatenating along the batch axis gives the two answers independent attention.
        width = max(block["input_ids"].size(1) for block in blocks)
        merged = {}
        for key in _INPUTS:
            fill = IGNORE_INDEX if key == "labels" else 0
            merged[key] = torch.cat([pad(block[key], (0, width - block[key].size(1)), value=fill)
                                     for block in blocks])
        return model_sequence_logps(model, **merged).chunk(2)

    def compute_secpo_output(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
    ) -> SecPOLossOutput:
        """Compute unreduced loss and rewards for one already-collated batch."""

        self._validate_inputs(inputs)

        policy = self._score_pair(model, inputs, _FORWARD_NAMES[:2])
        with torch.no_grad(), _adapter_disabled_context(model):
            reference = self._score_pair(model, inputs, _FORWARD_NAMES[2:])
        return secpo_loss(*policy, *reference, beta=self.beta)

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the mean sigmoid SecPO loss for ``transformers.Trainer``."""

        del num_items_in_batch  # SecPO is defined as a mean over preference pairs.
        output = self.compute_secpo_output(model, inputs)
        loss = output.losses.mean()
        if not return_outputs:
            return loss
        return loss, {
            "logits": output.logits.detach(),
            "chosen_rewards": output.chosen_rewards,
            "rejected_rewards": output.rejected_rewards,
        }
