"""Shared JSON-configured CLI for the released Llama and Qwen SecPO runs."""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Keep the release self-contained and local-only with respect to experiment
# reporting. Model files may still be downloaded from the model hub.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DISABLE_TELEMETRY"] = "1"

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, set_seed

from .models import load_hf_tokenizer

from .data import BenignReferenceCollator, _batch_engine, load_preference_dataset, prepare_response_pair
from .online_training import FileAttackExchange, OnlineAttackCollator
from .trainer import SecPOTrainer
from .training_config import config_values, integer, known_model, number, read_config


@dataclass(frozen=True)
class SecPOTrainingConfig:
    """Strict schema for a released main-experiment JSON configuration."""

    model_name_or_path: str
    model_revision: str
    data_file: str
    output_dir: str
    beta: float
    max_length: int
    learning_rate: float
    num_train_epochs: float
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    warmup_ratio: float
    bf16: bool
    gradient_checkpointing: bool
    gradient_checkpointing_use_reentrant: bool
    lora_r: int
    lora_alpha: float
    lora_dropout: float
    lora_target_modules: tuple[str, ...]
    logging_steps: int
    save_strategy: str
    report_to: str
    save_steps: int = 500
    max_prompt_length: int | None = None
    seed: int = 42
    data_seed: int | None = None
    dataloader_drop_last: bool = False
    max_steps: int = -1
    attn_implementation: str | None = None
    torch_dtype: str = "bfloat16"
    optim: str = "adamw_torch"
    lr_scheduler_type: str = "linear"
    max_grad_norm: float = 1.0
    ddp_find_unused_parameters: bool = False
    append_eos: bool = True
    trust_remote_code: bool = False
    online_exchange_dir: str | None = None
    online_timeout_seconds: float = 1800.0
    online_poll_seconds: float = 1.0
    online_retain_files: bool = False
    batch_pairs: bool = False
    deterministic: bool = False
    use_cpu: bool = False
    model_parallel_gib: int | None = None


def _public_model_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("model_name_or_path must be a non-empty public model id")
    value = value.strip()
    path = Path(value)
    if path.is_absolute() or value.startswith((".", "~")) or path.exists():
        raise ValueError(
            "model_name_or_path must be a public model id, not a local path; "
            "PEFT stores this value in adapter metadata"
        )
    pieces = value.split("/")
    if len(pieces) != 2 or any(not piece for piece in pieces):
        raise ValueError(
            "model_name_or_path must use the public 'organization/model' form"
        )
    return value


def _immutable_model_revision(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise ValueError(
            "model_revision must be a lowercase 40-character commit digest"
        )
    return value


def _validate_online_checkpoint_publication(config: SecPOTrainingConfig) -> None:
    """Require a loadable current-policy adapter after every optimizer step."""

    if config.online_exchange_dir is None:
        return
    if config.save_strategy != "steps" or config.save_steps != 1:
        raise ValueError(
            "online current-policy training requires save_strategy='steps' "
            "and save_steps=1 so every optimizer step publishes a PEFT "
            "checkpoint for the attack worker"
        )


def parse_training_config(raw: dict[str, Any]) -> SecPOTrainingConfig:
    """Validate a decoded configuration object and return its typed form."""

    values = config_values(SecPOTrainingConfig, raw)
    values["model_name_or_path"] = _public_model_id(values["model_name_or_path"])
    values["model_revision"] = _immutable_model_revision(values["model_revision"])
    for name in ("per_device_train_batch_size", "gradient_accumulation_steps",
                 "lora_r", "logging_steps", "save_steps"):
        integer(name, values[name])
    for name in ("num_train_epochs", "lora_alpha", "online_timeout_seconds", "online_poll_seconds"):
        number(name, values[name])
    number("max_grad_norm", values["max_grad_norm"], allow_zero=True)
    number("lora_dropout", values["lora_dropout"], allow_zero=True, upper=1)
    if values["data_seed"] is not None:
        integer("data_seed", values["data_seed"], minimum=0)
    if values["model_parallel_gib"] is not None:
        integer("model_parallel_gib", values["model_parallel_gib"])
    steps = values["max_steps"]
    if type(steps) is not int or steps < -1 or steps == 0:
        raise ValueError("max_steps must be -1 or a positive integer")

    for name in ("bf16", "gradient_checkpointing", "gradient_checkpointing_use_reentrant",
                 "ddp_find_unused_parameters", "append_eos", "trust_remote_code",
                 "online_retain_files", "dataloader_drop_last", "batch_pairs", "deterministic", "use_cpu"):
        if type(values[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    for name in ("optim", "attn_implementation", "online_exchange_dir"):
        value = values[name]
        if value is None and name != "optim":
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if values["online_exchange_dir"] is not None:
        values["online_exchange_dir"] = values["online_exchange_dir"].strip()
    choices = {
        "save_strategy": ("no", "steps", "epoch"),
        "torch_dtype": ("bfloat16", "float16", "float32"),
        "lr_scheduler_type": ("linear", "cosine", "constant", "constant_with_warmup"),
    }
    for name, allowed in choices.items():
        if values[name] not in allowed:
            raise ValueError(f"{name} must be one of: {', '.join(allowed)}")
    if values["report_to"] != "none":
        raise ValueError("report_to must be 'none' because external telemetry is disabled")

    modules = values["lora_target_modules"]
    if (
        not isinstance(modules, list)
        or not modules
        or any(not isinstance(name, str) or not name.strip() for name in modules)
    ):
        raise ValueError("lora_target_modules must be a non-empty list of strings")
    normalized_modules = tuple(name.strip() for name in modules)
    if len(set(normalized_modules)) != len(normalized_modules):
        raise ValueError("lora_target_modules must not contain duplicates")
    values["lora_target_modules"] = normalized_modules

    config = SecPOTrainingConfig(**values)
    if config.bf16 and config.torch_dtype != "bfloat16":
        raise ValueError("bf16=true requires torch_dtype='bfloat16'")
    _validate_online_checkpoint_publication(config)
    return config


def load_training_config(path: str | Path, *, model: str | None = None) -> SecPOTrainingConfig:
    """Read and strictly validate a SecPO model/training JSON file."""

    return parse_training_config(read_config(path, model))


def _torch_dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _load_tokenizer(config: SecPOTrainingConfig) -> Any:
    profile = known_model(config.model_name_or_path)
    subfolder = profile.tokenizer_subfolder if profile else None
    tokenizer = load_hf_tokenizer(
        AutoTokenizer,
        config.model_name_or_path,
        revision=config.model_revision,
        use_fast=True, subfolder=subfolder or "",
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("the selected tokenizer must define an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _load_policy(config: SecPOTrainingConfig) -> torch.nn.Module:
    model_kwargs: dict[str, Any] = {
        "dtype": _torch_dtype(config.torch_dtype),
        "use_kernels": False,
        "trust_remote_code": config.trust_remote_code,
    }
    if config.attn_implementation is not None:
        model_kwargs["attn_implementation"] = config.attn_implementation

    if config.model_parallel_gib is not None:
        # One process owns a single sharded policy and its adapter-free reference.
        if config.use_cpu or int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() < 2:
            raise ValueError("model_parallel_gib requires one process and at least two visible GPUs")
        if config.gradient_checkpointing:
            from transformers.modeling_layers import GradientCheckpointingLayer
            # Legacy layers checkpoint before Accelerate moves the inputs, so
            # dropout replay can restore the wrong device's random state.
            if GradientCheckpointingLayer.__call__ is not torch.nn.Module.__call__:
                raise ValueError("For sharded checkpointing use the shared environment or disable gradient_checkpointing")
        budget = config.model_parallel_gib * 2**30
        model_kwargs.update(device_map="balanced", max_memory=dict.fromkeys(range(torch.cuda.device_count()), budget))

    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        revision=config.model_revision,
        **model_kwargs,
    )
    if config.model_parallel_gib is not None:
        devices = {p.device for p in base_model.parameters()}
        if any(device.type != "cuda" for device in devices):
            raise ValueError("Model did not fit on the visible GPUs. Training requires all weights on CUDA.")
        if len(devices) < 2:
            raise ValueError("Model fits on one GPU. Use one visible GPU or reduce model_parallel_gib.")
    base_model.config.use_cache = False
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(config.lora_target_modules),
    )
    policy = get_peft_model(base_model, lora_config)
    if config.gradient_checkpointing:
        # The frozen embedding output must require gradients for checkpointed
        # LoRA layers downstream. This hook does not unfreeze the embeddings.
        policy.enable_input_require_grads()
    return policy


def _filter_token_budget(
    dataset: Any,
    tokenizer: Any,
    limit: int | None,
    fields: tuple[str, str] = ("prompt", "clean_prompt"),
    name: str = "Prompt",
    *,
    append_eos: bool = False,
) -> Any:
    """Check both lengths, counting a missing EOS exactly as the collator does."""
    if limit is None:
        return dataset

    engine = _batch_engine(tokenizer)

    def within_budget(batch, indices):
        texts = batch[fields[0]] + batch[fields[1]]
        if engine is not None:
            encoded = engine.encode_batch_fast(texts, add_special_tokens=False)
        elif getattr(tokenizer, "is_fast", False):
            encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        else:
            encoded = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
        # Check both responses even if one already exceeds the budget.
        n = len(indices)
        keep = []
        pairs = zip(batch.get("_source_index", indices), encoded[:n], encoded[n:], strict=True)
        for i, (index, a, b) in enumerate(pairs):
            if fields == ("chosen", "rejected"):
                a, b = prepare_response_pair(
                    tokenizer, (texts[i], texts[n + i]), (a.ids, b.ids) if engine is not None else (a, b),
                    append_eos=append_eos, row_index=index,
                )
            elif not len(a) or not len(b):
                raise ValueError(f"tokenizer produced an empty {name.lower()} sequence")
            keep.append(max(len(a), len(b)) <= limit)
        return keep

    original_size = len(dataset)
    dataset = dataset.filter(
        within_budget, batched=True, batch_size=128, with_indices=True,
        desc=f"Filtering {name.lower()}s over {limit} tokens",
    )
    if len(dataset) == 0:
        raise ValueError(f"all {original_size} records have a {name.lower()} over {limit} tokens")
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            f"{name}-length filter kept {len(dataset)}/{original_size} records.",
            flush=True,
        )
    return dataset


def _load_training_data(config: SecPOTrainingConfig, tokenizer: Any) -> Any:
    """Apply the same pair selection to training and local timing runs."""
    dataset = load_preference_dataset(config.data_file)
    # Report the original file index even when the prompt filter drops earlier rows.
    dataset = dataset.add_column("_source_index", list(range(len(dataset))))
    dataset = _filter_token_budget(dataset, tokenizer, config.max_prompt_length)
    # Reserve one prompt token and keep the entire answer, including any appended EOS.
    dataset = _filter_token_budget(
        dataset, tokenizer, config.max_length - 1, ("chosen", "rejected"),
        "Response", append_eos=config.append_eos,
    )
    return dataset.remove_columns("_source_index")


def _build_training_arguments(config: SecPOTrainingConfig) -> TrainingArguments:
    """Build Trainer arguments, keeping model-specific data controls explicit."""

    forwarded = (
        "output_dir", "learning_rate", "per_device_train_batch_size", "gradient_accumulation_steps",
        "num_train_epochs", "bf16", "optim", "use_cpu",
        "lr_scheduler_type", "max_grad_norm", "logging_steps", "save_strategy", "save_steps",
        "ddp_find_unused_parameters", "seed", "dataloader_drop_last", "max_steps",
    )
    # Transformers renamed this pair of arguments within the 5.x series.
    key = "activation_checkpointing" if hasattr(TrainingArguments, "activation_checkpointing") else "gradient_checkpointing"
    checkpointing = {key: config.gradient_checkpointing,
                     f"{key}_kwargs": {"use_reentrant": config.gradient_checkpointing_use_reentrant}}
    return TrainingArguments(
        **{name: getattr(config, name) for name in forwarded}, **checkpointing,
        warmup_steps=config.warmup_ratio, fp16=False, report_to="none", remove_unused_columns=False,
        data_seed=config.seed if config.data_seed is None else config.data_seed,
    )


def build_trainer(config: SecPOTrainingConfig) -> tuple[SecPOTrainer, Any]:
    """Construct the policy, validated dataset, collator, and Trainer."""

    # Direct callers can construct the dataclass without going through the parser.
    _validate_online_checkpoint_publication(config)

    # Trainer sets the seed after constructing the policy. Seed the LoRA
    # initialization too, before the first random parameter is allocated.
    if config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    set_seed(config.seed, deterministic=config.deterministic)
    tokenizer = _load_tokenizer(config)
    dataset = _load_training_data(config, tokenizer)
    policy = _load_policy(config)
    training_args = _build_training_arguments(config)
    collator: Any = BenignReferenceCollator(
        tokenizer=tokenizer,
        max_length=config.max_length,
        max_prompt_length=config.max_prompt_length,
        append_eos=config.append_eos,
    )
    if config.online_exchange_dir is not None:
        # Keep the exchange in the rank's main process. Multiple DataLoader
        # workers would each own an independent request sequence.
        exchange = FileAttackExchange(
            config.online_exchange_dir,
            timeout_seconds=config.online_timeout_seconds,
            poll_seconds=config.online_poll_seconds,
            retain_files=config.online_retain_files,
        )
        collator = OnlineAttackCollator(
            collator,
            exchange,
            rank=int(os.environ.get("RANK", "0")),
        )
    trainer = SecPOTrainer(
        model=policy,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        processing_class=tokenizer,
        beta=config.beta, batch_pairs=config.batch_pairs,
    )
    return trainer, tokenizer


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the benign-reference SecPO objective.")
    parser.add_argument("--config", required=True, help="SecPO training JSON file")
    parser.add_argument("--model-parallel-gib", type=int,
                        help="Split one model across visible GPUs with this weight budget per GPU in GiB")
    parser.add_argument("--use-cpu", action=argparse.BooleanOptionalAction, default=None,
                        help="Run the local trainer on CPU, including BF16 on supported CPUs")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None,
                        help="Request deterministic PyTorch kernels and preserve full projection shapes")
    parser.add_argument("--batch-pairs", action=argparse.BooleanOptionalAction, default=None,
                        help="Batch chosen and rejected rows together. Changes padding and dropout draws.")
    parser.add_argument("--data-file", help="Override the prepared preference path")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", help="Registered model id or alias. Also selects data and output paths.")
    models.add_argument("--model-name-or-path", help="Override the public base model id")
    parser.add_argument("--model-revision", help="Immutable 40-character model commit")
    parser.add_argument("--output-dir", help="Override the local output directory")
    parser.add_argument("--resume-from-checkpoint", help="Local Transformers checkpoint directory")
    parser.add_argument("--online-exchange-dir", help="Shared worker directory, requires stable sample ids")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _argument_parser().parse_args(argv)
    raw = read_config(args.config, args.model)
    if not isinstance(raw, dict):
        raise ValueError("the training configuration must be a JSON object")
    overrides = {
        key: value for key, value in vars(args).items()
        if value is not None and key not in ("config", "model", "resume_from_checkpoint")
    }
    if args.model_name_or_path is not None and args.model_revision is None:
        raise SystemExit("--model-name-or-path requires the matching --model-revision")
    # Apply the same path and type checks to CLI overrides as to JSON values.
    config = parse_training_config({**raw, **overrides})

    trainer, tokenizer = build_trainer(config)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_state()
    trainer.save_model(config.output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(config.output_dir)


if __name__ == "__main__":
    main()
