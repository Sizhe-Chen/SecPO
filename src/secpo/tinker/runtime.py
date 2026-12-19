"""Tinker SDK calls for one SecPO or DPO optimization step.

The SDK is imported lazily, so configuration, data, and loss code stay usable
(and testable) without it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from inspect import signature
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
    reference_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None


@dataclass(frozen=True)
class StepResult:
    metrics: dict[str, float | int]
    backward_result: Any
    optimizer_result: Any


def _resolved(value: Any) -> Any:
    """Accept both the SDK's futures and synchronous client implementations."""
    return value.result() if callable(getattr(value, "result", None)) else value


def _check_model(client: Any, model_name: str) -> None:
    capabilities = getattr(client, "get_server_capabilities", None)
    if not callable(capabilities):
        return
    models = _resolved(capabilities()).supported_models
    model = next((item for item in models if item.model_name == model_name), None)
    if model is None or any(getattr(model, field, None) is False for field in ("trainable", "sampleable")):
        raise ValueError(
            f"Tinker does not offer {model_name!r} for both training and reference scoring "
            "on this account. Check the exact model ID and context suffix, or train locally. "
            "No substitute was selected."
        )


def create_tinker_clients(
    config: TinkerTrainingConfig,
    *,
    service_client: Any | None = None,
    tinker_module: Any | None = None,
) -> TinkerClients:
    """Freeze the initial, no-op LoRA as a sampling client before any update."""
    tinker = tinker_sdk(tinker_module)
    # SDK 0.43 exposes capabilities without opening a training session.
    if service_client is None and hasattr(tinker, "RestClient"):
        _check_model(tinker.RestClient(), config.model_name)
        service_client = tinker.ServiceClient()
    else:
        if service_client is None:
            service_client = tinker.ServiceClient()
        _check_model(service_client, config.model_name)
    training = service_client.create_lora_training_client(
        base_model=config.model_name,
        rank=config.lora_rank,
        seed=config.seed,
        train_mlp=config.train_mlp,
        train_attn=config.train_attn,
        train_unembed=config.train_unembed,
    )
    training = _resolved(training)
    reference = _resolved(training.save_weights_and_get_sampling_client())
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
    return [seq for p in pairs for seq in (
        (p.reference_chosen, p.reference_rejected) if reference else (p.policy_chosen, p.policy_rejected)
    )]


def to_datum(sequence: ShiftedSequence, tinker: Any) -> Any:
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(list(sequence.input_tokens)),
        loss_fn_inputs={"target_tokens": list(sequence.target_tokens), "weights": list(sequence.weights)},
    )


def score_reference(
    pairs: Sequence[TokenizedPair],
    reference_client: Any,
    *,
    tinker_module: Any | None = None,
    response_only: bool = False,
) -> list[torch.Tensor]:
    """Submit in pair order before waiting. Only training can omit masked scores."""
    if not pairs:
        raise ValueError("a batch must contain at least one pair")
    tinker = tinker_sdk(tinker_module)
    compute = reference_client.compute_logprobs
    try:
        limited = response_only and "prompt_logprobs_last_n" in signature(compute).parameters
    except (TypeError, ValueError):
        limited = False
    sequences = _ordered(pairs, reference=True)
    futures = [
        compute(tinker.ModelInput.from_ints(list(seq.full_tokens)),
                **({"prompt_logprobs_last_n": seq.response_length} if limited else {}))
        for seq in sequences
    ]
    scores = []
    for i, (future, seq) in enumerate(zip(futures, sequences, strict=True)):
        values = list(future.result())
        if len(values) != seq.full_length or values[0] is not None:
            raise ValueError(
                f"reference[{i}] returned {len(values)} logprobs for "
                f"{seq.full_length} tokens (the first must be None)"
            )
        # SDK 0.43 can serve the entire prompt from its prefix cache. Fill
        # only omitted positions, keeping the exact shifted dot-product layout.
        omit = limited and values[:seq.prompt_length] == [None] * seq.prompt_length
        start = seq.prompt_length if omit else 1
        shifted = values[start:]
        # The SDK returns plain Python numbers. Preserve the original scalar
        # checks for numeric subclasses without paying for them per token.
        numeric = set(map(type, shifted)) <= {float, int} or all(
            isinstance(v, (float, int)) and not isinstance(v, bool) for v in shifted
        )
        if not numeric or not all(map(math.isfinite, shifted)):
            raise ValueError(f"reference[{i}] contains a missing or non-finite logprob")
        scores.append(torch.tensor([0.0] * (start - 1) + shifted, dtype=torch.float32))
    return scores


def _reference_batch(pairs, clients, tinker):
    """Reuse a frozen snapshot by original row only within this training run."""
    cache = getattr(clients, "reference_cache", None)
    if cache is None:
        return score_reference(pairs, clients.reference, tinker_module=tinker, response_only=True)
    missing = [p for p in pairs if p.source_index not in cache]
    if missing:
        scores = score_reference(missing, clients.reference, tinker_module=tinker, response_only=True)
        for p, chosen, rejected in zip(missing, scores[::2], scores[1::2], strict=True):
            cache[p.source_index] = (chosen, rejected)
    return [score for p in pairs for score in cache[p.source_index]]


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
            policy_logprobs, reference_logprobs, policy_weights, reference_weights, beta=beta,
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
    reference_logprobs: Sequence[torch.Tensor] | None = None,
) -> StepResult:
    """Score the reference, run the custom backward pass, and apply one AdamW update."""

    if not pairs:
        raise ValueError("a batch must contain at least one pair")
    tinker = tinker_sdk(tinker_module)
    policy = _ordered(pairs, reference=False)
    datums = [to_datum(sequence, tinker) for sequence in policy]
    if reference_logprobs is None:
        reference_logprobs = _reference_batch(pairs, clients, tinker)
    callback = make_loss_callback(pairs, reference_logprobs, beta=config.beta)
    learning_rate = scheduled_learning_rate(
        config.learning_rate,
        step=step,
        total_steps=total_steps,
        warmup_ratio=config.warmup_ratio,
        schedule=config.lr_scheduler_type,
    )
    params = tinker.AdamParams(
        learning_rate=learning_rate, beta1=config.adam_beta1, beta2=config.adam_beta2,
        eps=config.adam_eps, weight_decay=config.weight_decay, grad_clip_norm=config.grad_clip_norm,
    )
    pending = clients.training.forward_backward_custom(datums, callback)
    # The pinned SDK guarantees in-order execution and rejects queued steps
    # if custom loss fails. Other clients retain the synchronous boundary.
    sdk_client = getattr(tinker, "TrainingClient", None)
    if isinstance(sdk_client, type) and isinstance(clients.training, sdk_client):
        update = clients.training.optim_step(params)
        backward, optimizer = pending.result(), update.result()
    else:
        backward = pending.result()
        optimizer = clients.training.optim_step(params).result()
    remote = getattr(backward, "metrics", None)
    if not isinstance(remote, dict):
        raise TypeError("Tinker backward result must expose a metrics dictionary")
    metrics: dict[str, float | int] = {key: float(value) for key, value in remote.items()}
    metrics.update(
        step=step,
        learning_rate=learning_rate,
        pairs=len(pairs),
        policy_tokens=sum(len(sequence.input_tokens) for sequence in policy),
    )
    return StepResult(metrics=metrics, backward_result=backward, optimizer_result=optimizer)
