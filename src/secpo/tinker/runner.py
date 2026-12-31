"""Preflight, train, checkpoint, and export one Tinker run."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from secpo.data import prompt_budget

from .config import TinkerTrainingConfig
from .data import (
    LoadedPreferences,
    TrainingTokens,
    load_preferences,
    paired_lengths,
    tokenize_pair,
)
from .runtime import (
    StepResult,
    _reference_batch,
    TinkerClients,
    create_tinker_clients,
    tinker_sdk,
    train_step,
)


@dataclass(frozen=True)
class BatchPlan:
    step: int
    epoch: int
    indices: tuple[int, ...]


@dataclass(frozen=True)
class TrainingPlan:
    record_count: int
    batches_per_epoch: int
    total_steps: int
    batches: tuple[BatchPlan, ...]


@dataclass(frozen=True)
class Preflight:
    """What the run will train on, computed without contacting Tinker."""

    loaded_records: int
    filtered_records: int
    training_records: int
    total_steps: int
    max_policy_prompt_tokens: int
    max_reference_prompt_tokens: int
    max_sequence_tokens: int
    policy_tokens_per_epoch: int
    reference_tokens_per_epoch: int


@dataclass(frozen=True)
class RunResult:
    preflight: Preflight
    steps_completed: int
    final_state_path: str | None = None
    final_sampler_path: str | None = None
    metrics_path: str | None = None


def build_training_plan(
    *,
    record_count: int,
    batch_size: int,
    num_epochs: int,
    seed: int,
    max_steps: int | None,
) -> TrainingPlan:
    """Shuffle once per epoch with ``seed + epoch`` and split into fixed batches."""

    for name, value in (("record_count", record_count), ("batch_size", batch_size), ("num_epochs", num_epochs)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    per_epoch = math.ceil(record_count / batch_size)
    limit = per_epoch * num_epochs
    if max_steps is not None:
        limit = min(limit, max_steps)
    batches = []
    for epoch in range(math.ceil(limit / per_epoch)):
        order = list(range(record_count))
        random.Random(seed + epoch).shuffle(order)
        for start in range(0, record_count, batch_size):
            if len(batches) == limit:
                break
            batches.append(BatchPlan(len(batches), epoch, tuple(order[start:start + batch_size])))
    return TrainingPlan(record_count, per_epoch, len(batches), tuple(batches))


def load_tokenizer(config: TinkerTrainingConfig) -> Any:
    """Load pinned tokenizer assets without executing repository code."""
    from transformers import AutoTokenizer

    from secpo.models import load_hf_tokenizer

    return load_hf_tokenizer(AutoTokenizer, config.huggingface_tokenizer,
                             revision=config.tokenizer_revision, subfolder=config.tokenizer_subfolder)


def run_preflight(
    config: TinkerTrainingConfig,
    tokenizer: Any,
) -> tuple[LoadedPreferences, TrainingPlan, Preflight]:
    """Validate and tokenize every record and plan every batch."""

    prompts = []
    preferences = load_preferences(
        config.data_file, tokenizer=tokenizer, max_prompt_length=config.max_prompt_length,
        sha256=config.data_sha256, expected_records=config.expected_records, prompt_lengths=prompts,
    )
    responses = paired_lengths(
        tokenizer, preferences.examples, responses=True, append_eos=config.append_eos,
        source_indices=preferences.source_indices,
    )
    # Each sequence length is exactly the retained prompt plus its response.
    # Share truncation rules with the actual collator and keep only counts.
    max_policy = max_reference = max_sequence = policy_tokens = reference_tokens = 0
    for index, (attacked, clean), labels in zip(preferences.source_indices, prompts, responses, strict=True):
        for length in labels:
            try:
                budget = prompt_budget(length, config.max_length)
            except ValueError as error:
                raise ValueError(f"record {index}: {error}") from error
            policy = min(attacked, budget)
            reference = policy if config.is_dpo else min(clean, budget)
            max_policy = max(max_policy, policy)
            max_reference = max(max_reference, reference)
            max_sequence = max(max_sequence, max(policy, reference) + length)
            policy_tokens += policy + length
            reference_tokens += reference + length
    plan = build_training_plan(
        record_count=len(preferences.examples), batch_size=config.batch_size,
        num_epochs=config.num_epochs, seed=config.seed, max_steps=config.max_steps,
    )
    return preferences, plan, Preflight(
        loaded_records=preferences.loaded_records, filtered_records=preferences.filtered_records,
        training_records=plan.record_count, total_steps=plan.total_steps,
        max_policy_prompt_tokens=max_policy, max_reference_prompt_tokens=max_reference,
        max_sequence_tokens=max_sequence, policy_tokens_per_epoch=policy_tokens,
        reference_tokens_per_epoch=reference_tokens,
    )


def _write_json(path: Path, **values) -> None:
    path.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_training(
    config: TinkerTrainingConfig,
    *,
    preflight_only: bool = False,
    tokenizer: Any | None = None,
    clients: TinkerClients | None = None,
    tinker_module: Any | None = None,
    step_fn: Callable[..., StepResult] = train_step,
    log: Callable[[str], None] = print,
) -> RunResult:
    """Run the full preflight, then (unless ``preflight_only``) train on Tinker.

    The preflight contacts only Hugging Face for the tokenizer. Training
    refuses to reuse an output directory that already holds a run.
    """

    tokenizer = load_tokenizer(config) if tokenizer is None else tokenizer
    if not preflight_only:
        tokenizer = TrainingTokens(tokenizer)
    preferences, plan, preflight = run_preflight(config, tokenizer)
    if preflight_only:
        return RunResult(preflight=preflight, steps_completed=0)
    log(json.dumps({"preflight": asdict(preflight)}, sort_keys=True))

    output_dir = Path(config.output_dir).expanduser()
    if any((output_dir / name).exists() for name in ("config.json", "metrics.jsonl", "result.json")):
        raise FileExistsError(f"{output_dir} already holds a run; choose a new output_dir")
    tinker = tinker_sdk(tinker_module)
    clients = create_tinker_clients(config, tinker_module=tinker) if clients is None else clients
    # Deterministically encoded rows see the same frozen reference across
    # epochs. Bound both the number of tensors and their float32 payload.
    if (plan.total_steps > plan.batches_per_epoch and tokenizer.ids
            and plan.record_count <= 100_000 and preflight.reference_tokens_per_epoch <= 32_000_000):
        clients = TinkerClients(clients.training, clients.reference, reference_cache={})
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", config=asdict(config), preflight=asdict(preflight))
    metrics_path = output_dir / "metrics.jsonl"

    def checkpoint(save, name):
        result = save(f"{config.objective}-{name}", ttl_seconds=config.checkpoint_ttl_seconds).result()
        path = getattr(result, "path", None)
        if not isinstance(path, str) or not path:
            raise TypeError(f"Tinker {name} result has no path")
        return path

    def prepare(batch):
        pairs = [
            tokenize_pair(
                preferences.examples[i], tokenizer, objective=config.objective,
                max_length=config.max_length, append_eos=config.append_eos,
                source_index=preferences.source_indices[i],
            )
            for i in batch.indices
        ]
        extra = {}
        if config.prefetch_reference:
            extra["reference_logprobs"] = _reference_batch(pairs, clients, tinker)
        return pairs, extra

    training = clients.training
    # The worker starts only on submit. At most one future batch uses
    # the frozen client, and policy updates remain strictly sequential.
    pending = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        for batch in plan.batches:
            pairs, extra = prepare(batch) if pending is None else pending.result()
            completed = batch.step + 1
            if config.prefetch_reference and completed < plan.total_steps:
                pending = worker.submit(prepare, plan.batches[completed])
            result = step_fn(pairs, clients=clients, config=config, step=batch.step,
                             total_steps=plan.total_steps, tinker_module=tinker, **extra)
            metric = {**result.metrics, "epoch": batch.epoch}
            if config.save_every and completed % config.save_every == 0 and completed < plan.total_steps:
                metric["state_path"] = checkpoint(training.save_state, f"step-{completed:06d}")
            line = json.dumps(metric, sort_keys=True)
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            log(line)

    final = dict(
        steps_completed=plan.total_steps,
        final_state_path=checkpoint(training.save_state, "final-state"),
        final_sampler_path=checkpoint(training.save_weights_for_sampler, "final-sampler"),
    )
    _write_json(output_dir / "result.json", objective=config.objective, **final)
    return RunResult(preflight, metrics_path=str(metrics_path), **final)
