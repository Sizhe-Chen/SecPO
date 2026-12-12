"""Preflight, train, checkpoint, and export one Tinker run."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

from .config import TinkerTrainingConfig
from .data import LoadedPreferences, TokenizedPair, load_preferences, tokenize_pair
from .runtime import StepResult, TinkerClients, create_tinker_clients, tinker_sdk, train_step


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
    batches_per_epoch = math.ceil(record_count / batch_size)
    limit = batches_per_epoch * num_epochs if max_steps is None else min(max_steps, batches_per_epoch * num_epochs)
    batches: list[BatchPlan] = []
    for epoch in range(num_epochs):
        order = list(range(record_count))
        random.Random(seed + epoch).shuffle(order)
        for start in range(0, record_count, batch_size):
            if len(batches) >= limit:
                break
            batches.append(BatchPlan(step=len(batches), epoch=epoch, indices=tuple(order[start : start + batch_size])))
    return TrainingPlan(
        record_count=record_count,
        batches_per_epoch=batches_per_epoch,
        total_steps=len(batches),
        batches=tuple(batches),
    )


def load_tokenizer(config: TinkerTrainingConfig) -> Any:
    """Load the Hugging Face tokenizer that matches the Tinker base model.

    Remote code is never executed. Models whose default tokenizer needs custom
    code may ship a standard one in a subfolder (``tokenizer_subfolder``).
    """

    from transformers import AutoTokenizer

    kwargs: dict[str, Any] = {"revision": config.tokenizer_revision}
    if config.tokenizer_subfolder is not None:
        kwargs["subfolder"] = config.tokenizer_subfolder
    return AutoTokenizer.from_pretrained(config.huggingface_tokenizer, **kwargs)


def _tokenize(
    preferences: LoadedPreferences,
    positions: Sequence[int],
    tokenizer: Any,
    config: TinkerTrainingConfig,
) -> list[TokenizedPair]:
    return [
        tokenize_pair(
            preferences.examples[position],
            tokenizer,
            objective=config.objective,
            max_length=config.max_length,
            append_eos=config.append_eos,
            source_index=preferences.source_indices[position],
        )
        for position in positions
    ]


def run_preflight(
    config: TinkerTrainingConfig,
    tokenizer: Any,
) -> tuple[LoadedPreferences, TrainingPlan, Preflight]:
    """Validate and tokenize every record and plan every batch."""

    preferences = load_preferences(
        config.data_file,
        tokenizer=tokenizer,
        max_prompt_length=config.max_prompt_length,
        sha256=config.data_sha256,
        expected_records=config.expected_records,
    )
    stats = {"policy_prompt": 0, "reference_prompt": 0, "sequence": 0, "policy_tokens": 0, "reference_tokens": 0}
    # Tokenize one record at a time; holding every pair would need gigabytes.
    for position in range(len(preferences.examples)):
        (pair,) = _tokenize(preferences, (position,), tokenizer, config)
        policy = (pair.policy_chosen, pair.policy_rejected)
        reference = (pair.reference_chosen, pair.reference_rejected)
        stats["policy_prompt"] = max(stats["policy_prompt"], *(s.prompt_length for s in policy))
        stats["reference_prompt"] = max(stats["reference_prompt"], *(s.prompt_length for s in reference))
        stats["sequence"] = max(stats["sequence"], *(s.full_length for s in policy + reference))
        stats["policy_tokens"] += sum(s.full_length for s in policy)
        stats["reference_tokens"] += sum(s.full_length for s in reference)
    plan = build_training_plan(
        record_count=len(preferences.examples),
        batch_size=config.batch_size,
        num_epochs=config.num_epochs,
        seed=config.seed,
        max_steps=config.max_steps,
    )
    preflight = Preflight(
        loaded_records=preferences.loaded_records,
        filtered_records=preferences.filtered_records,
        training_records=len(preferences.examples),
        total_steps=plan.total_steps,
        max_policy_prompt_tokens=stats["policy_prompt"],
        max_reference_prompt_tokens=stats["reference_prompt"],
        max_sequence_tokens=stats["sequence"],
        policy_tokens_per_epoch=stats["policy_tokens"],
        reference_tokens_per_epoch=stats["reference_tokens"],
    )
    return preferences, plan, preflight


def _saved_path(result: Any, label: str) -> str:
    path = getattr(result, "path", None)
    if not isinstance(path, str) or not path:
        raise TypeError(f"Tinker {label} result has no path")
    return path


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")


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
    preferences, plan, preflight = run_preflight(config, tokenizer)
    log(json.dumps({"preflight": asdict(preflight)}, sort_keys=True))
    if preflight_only:
        return RunResult(preflight=preflight, steps_completed=0)

    output_dir = Path(config.output_dir).expanduser()
    if any((output_dir / name).exists() for name in ("config.json", "metrics.jsonl", "result.json")):
        raise FileExistsError(f"{output_dir} already holds a run; choose a new output_dir")
    tinker = tinker_sdk(tinker_module)
    clients = create_tinker_clients(config, tinker_module=tinker) if clients is None else clients
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps({"config": asdict(config), "preflight": asdict(preflight)}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    metrics_path = output_dir / "metrics.jsonl"
    prefix = config.objective
    for batch in plan.batches:
        pairs = _tokenize(preferences, batch.indices, tokenizer, config)
        result = step_fn(
            pairs,
            clients=clients,
            config=config,
            step=batch.step,
            total_steps=plan.total_steps,
            tinker_module=tinker,
        )
        metric: dict[str, Any] = {**result.metrics, "epoch": batch.epoch}
        completed = batch.step + 1
        if config.save_every and completed % config.save_every == 0 and completed < plan.total_steps:
            saved = clients.training.save_state(
                f"{prefix}-step-{completed:06d}", ttl_seconds=config.checkpoint_ttl_seconds
            ).result()
            metric["state_path"] = _saved_path(saved, "checkpoint")
        _append_jsonl(metrics_path, metric)
        log(json.dumps(metric, sort_keys=True))

    state = clients.training.save_state(f"{prefix}-final-state", ttl_seconds=config.checkpoint_ttl_seconds).result()
    sampler = clients.training.save_weights_for_sampler(
        f"{prefix}-final-sampler", ttl_seconds=config.checkpoint_ttl_seconds
    ).result()
    result = RunResult(
        preflight=preflight,
        steps_completed=plan.total_steps,
        final_state_path=_saved_path(state, "final state"),
        final_sampler_path=_saved_path(sampler, "final sampler"),
        metrics_path=str(metrics_path),
    )
    (output_dir / "result.json").write_text(
        json.dumps(
            {
                "objective": config.objective,
                "steps_completed": result.steps_completed,
                "final_state_path": result.final_state_path,
                "final_sampler_path": result.final_sampler_path,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return result
