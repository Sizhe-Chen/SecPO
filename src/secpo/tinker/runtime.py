"""Tinker SDK calls for one SecPO or DPO optimization step.

The SDK is imported lazily, so configuration, data, and loss code stay usable
(and testable) without it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch

from .config import TinkerTrainingConfig
from .data import ShiftedSequence, TokenizedPair
from .loss import compute_preference_loss


def tinker_sdk(module: Any | None = None) -> Any:
    if module is not None:
        return module
    try:
        import tinker
    except ImportError as error:  # pragma: no cover - installation error path
        raise RuntimeError("Tinker training requires: pip install -e '.[tinker]'") from error
    return tinker


@dataclass(frozen=True)
class TinkerClients:
    """The trainable LoRA policy and a frozen sampling snapshot of its initial weights."""

    training: Any
    reference: Any


@dataclass(frozen=True)
class StepResult:
    metrics: dict[str, float | int]
    backward_result: Any
    optimizer_result: Any


def create_tinker_clients(
    config: TinkerTrainingConfig,
    *,
    service_client: Any | None = None,
    tinker_module: Any | None = None,
) -> TinkerClients:
    """Create the LoRA policy and freeze its initial weights as the reference.

    LoRA starts as an exact no-op, so the snapshot taken before the first
    update scores like the base model, matching the GPU trainer's reference
    (the same model with its adapter disabled).
    """

    tinker = tinker_sdk(tinker_module)
    if service_client is None:
        service_client = tinker.ServiceClient()
    training = service_client.create_lora_training_client(
        base_model=config.model_name,
        rank=config.lora_rank,
        seed=config.seed,
        train_mlp=config.train_mlp,
        train_attn=config.train_attn,
        train_unembed=config.train_unembed,
    )
    reference = training.save_weights_and_get_sampling_client()
    return TinkerClients(training=training, reference=reference)


def scheduled_learning_rate(
    peak: float,
    *,
    step: int,
    total_steps: int,
    warmup_ratio: float,
    schedule: str,
) -> float:
    """Warmup then linear/cosine/constant decay, matching Transformers schedulers."""

    if not math.isfinite(peak) or peak <= 0:
        raise ValueError("peak learning rate must be finite and positive")
    if type(step) is not int or type(total_steps) is not int or not 0 <= step < total_steps:
        raise ValueError("step must satisfy 0 <= step < total_steps")
    if not 0 <= warmup_ratio <= 1:
        raise ValueError("warmup_ratio must be between 0 and 1")
    warmup_steps = math.ceil(total_steps * warmup_ratio)
    if step < warmup_steps:
        return peak * step / max(1, warmup_steps)
    if schedule == "constant":
        return peak
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    if schedule == "linear":
        return peak * max(0.0, 1.0 - progress)
    if schedule == "cosine":
        return peak * 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"unsupported schedule: {schedule!r}")


def _ordered(pairs: Sequence[TokenizedPair], *, reference: bool) -> list[ShiftedSequence]:
    ordered: list[ShiftedSequence] = []
    for pair in pairs:
        if reference:
            ordered.extend((pair.reference_chosen, pair.reference_rejected))
        else:
            ordered.extend((pair.policy_chosen, pair.policy_rejected))
    return ordered


def to_datum(sequence: ShiftedSequence, tinker: Any) -> Any:
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(list(sequence.input_tokens)),
        loss_fn_inputs={
            "target_tokens": list(sequence.target_tokens),
            "weights": list(sequence.weights),
        },
    )


def score_reference(
    pairs: Sequence[TokenizedPair],
    reference_client: Any,
    *,
    tinker_module: Any | None = None,
) -> list[torch.Tensor]:
    """Score reference sequences with the frozen client, shifted to target positions.

    All requests are submitted before any result is awaited so the SDK can
    overlap them.
    """

    tinker = tinker_sdk(tinker_module)
    sequences = _ordered(pairs, reference=True)
    if not sequences:
        raise ValueError("a batch must contain at least one pair")
    futures = [
        reference_client.compute_logprobs(tinker.ModelInput.from_ints(list(sequence.full_tokens)))
        for sequence in sequences
    ]
    scored: list[torch.Tensor] = []
    for index, (future, sequence) in enumerate(zip(futures, sequences)):
        values = list(future.result())
        if len(values) != sequence.full_length or values[0] is not None:
            raise ValueError(
                f"reference[{index}] returned {len(values)} logprobs for "
                f"{sequence.full_length} tokens (the first must be None)"
            )
        shifted = values[1:]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in shifted
        ):
            raise ValueError(f"reference[{index}] contains a missing or non-finite logprob")
        scored.append(torch.tensor(shifted, dtype=torch.float32))
    return scored


def make_loss_callback(
    pairs: Sequence[TokenizedPair],
    reference_logprobs: Sequence[torch.Tensor],
    *,
    beta: float,
) -> Callable[[list[Any], list[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """Bind reference scores and response masks for ``forward_backward_custom``."""

    policy_weights = [sequence.weights for sequence in _ordered(pairs, reference=False)]
    reference_weights = [sequence.weights for sequence in _ordered(pairs, reference=True)]
    if len(reference_logprobs) != len(reference_weights):
        raise ValueError("expected chosen and rejected reference scores for every pair")

    def callback(data: list[Any], policy_logprobs: list[torch.Tensor]):
        if len(data) != len(policy_weights):
            raise ValueError("Tinker callback data does not match the batch")
        return compute_preference_loss(
            policy_logprobs,
            reference_logprobs,
            policy_weights,
            reference_weights,
            beta=beta,
        )

    return callback


def train_step(
    pairs: Sequence[TokenizedPair],
    *,
    clients: TinkerClients,
    config: TinkerTrainingConfig,
    step: int,
    total_steps: int,
    tinker_module: Any | None = None,
) -> StepResult:
    """Score the reference, run the custom backward pass, and apply one AdamW update."""

    if not pairs:
        raise ValueError("a batch must contain at least one pair")
    tinker = tinker_sdk(tinker_module)
    datums = [to_datum(sequence, tinker) for sequence in _ordered(pairs, reference=False)]
    reference_logprobs = score_reference(pairs, clients.reference, tinker_module=tinker)
    callback = make_loss_callback(pairs, reference_logprobs, beta=config.beta)
    learning_rate = scheduled_learning_rate(
        config.learning_rate,
        step=step,
        total_steps=total_steps,
        warmup_ratio=config.warmup_ratio,
        schedule=config.lr_scheduler_type,
    )
    backward = clients.training.forward_backward_custom(datums, callback).result()
    optimizer = clients.training.optim_step(
        tinker.AdamParams(
            learning_rate=learning_rate,
            beta1=config.adam_beta1,
            beta2=config.adam_beta2,
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
            grad_clip_norm=config.grad_clip_norm,
        )
    ).result()
    remote = getattr(backward, "metrics", None)
    if not isinstance(remote, dict):
        raise TypeError("Tinker backward result must expose a metrics dictionary")
    metrics: dict[str, float | int] = {key: float(value) for key, value in remote.items()}
    metrics.update(
        step=step,
        learning_rate=learning_rate,
        pairs=len(pairs),
        policy_tokens=sum(len(sequence.input_tokens) for sequence in _ordered(pairs, reference=False)),
    )
    return StepResult(metrics=metrics, backward_result=backward, optimizer_result=optimizer)
