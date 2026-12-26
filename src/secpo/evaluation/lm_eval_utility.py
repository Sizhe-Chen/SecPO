"""Strict lm-eval command builder for the released utility suites.

The actual benchmark datasets and ``lm-evaluation-harness`` remain external
dependencies with their own licenses.  This wrapper freezes the task IDs,
few-shot counts, seeds, model arguments, and output layout used by a run.  It
prints commands by default and executes them only with an explicit flag.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any, Sequence

from secpo.models import MODELS, ModelSpec, compatibility_tokenizer_dir
from .reference_utility import _section, execution_options
from secpo.subprocess_env import build_subprocess_environment, isolated_environment


@dataclass(frozen=True)
class UtilityTask:
    """One independently resumable lm-eval task invocation."""

    task: str
    num_fewshot: int
    metric: str
    max_gen_toks: int | None = None
    fewshot_as_multiturn: bool | None = None
    stop_sequence: str | None = None


@dataclass(frozen=True)
class UtilityConfig:
    """Validated utility-evaluation configuration."""

    model_name_or_path: str
    model_revision: str
    tasks: tuple[UtilityTask, ...]
    batch_size: str
    dtype: str
    seed: int
    trust_remote_code: bool
    apply_chat_template: bool


_MODEL_REVISION = re.compile(r"^[0-9a-f]{40}$")


def _public_model_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("model_name_or_path must be a public model id")
    value = value.strip()
    parts = value.split("/")
    if len(parts) != 2 or any(not re.fullmatch(r"\w[\w.-]*", part) for part in parts):
        raise ValueError("model_name_or_path must use organization/model form")
    return value


def parse_utility_config(value: Any) -> UtilityConfig:
    """Strictly validate a decoded utility JSON object."""

    _section(value, UtilityConfig, "utility config")
    model_id = _public_model_id(value["model_name_or_path"])
    model_revision = value["model_revision"]
    if not isinstance(model_revision, str) or not _MODEL_REVISION.fullmatch(model_revision):
        raise ValueError("model_revision must be an immutable 40-character commit")
    rows = value["tasks"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("tasks must be a non-empty list")
    tasks = {}
    for index, row in enumerate(rows):
        label = f"tasks[{index}]"
        # Older configs delegate generation and formatting to lm-eval.
        if not isinstance(row, dict):
            raise ValueError(f"{label} must be a JSON object")
        optional = dict(max_gen_toks=None, fewshot_as_multiturn=None, stop_sequence=None)
        item = UtilityTask(**_section({**optional, **row}, UtilityTask, label))
        name = item.task
        if (not isinstance(name, str) or not name or name in {".", ".."} or name.startswith("-")
                or re.search(r"[,=/\\\s\x00]", name)):
            raise ValueError(f"{label}.task is invalid")
        if name in tasks:
            raise ValueError(f"duplicate task {name!r}")
        if type(item.num_fewshot) is not int or item.num_fewshot < 0:
            raise ValueError(f"{label}.num_fewshot must be non-negative")
        if not isinstance(item.metric, str) or not item.metric.strip():
            raise ValueError(f"{label}.metric must be non-empty")
        if "max_gen_toks" in row and (type(item.max_gen_toks) is not int or item.max_gen_toks < 1):
            raise ValueError(f"{label}.max_gen_toks must be a positive integer")
        if "fewshot_as_multiturn" in row and (
            type(item.fewshot_as_multiturn) is not bool or not value["apply_chat_template"]
            or not item.num_fewshot
        ):
            raise ValueError(f"{label}.fewshot_as_multiturn requires a boolean, chat template and examples")
        # The pinned CLI separates NAME=VALUE pairs at every comma.
        if "stop_sequence" in row and (
            not isinstance(item.stop_sequence, str) or not item.stop_sequence
            or "," in item.stop_sequence or "\x00" in item.stop_sequence
        ):
            raise ValueError(f"{label}.stop_sequence must be nonempty and free of commas and NULs")
        tasks[name] = item
    batch_size = value["batch_size"]
    if not isinstance(batch_size, str) or not re.fullmatch(r"auto(?::[1-9]\d*)?|[1-9]\d*", batch_size):
        raise ValueError("batch_size must be a positive integer string, 'auto' or 'auto:N' for positive N")
    if value["dtype"] not in {"bfloat16", "float16", "float32"}:
        raise ValueError("dtype must be bfloat16, float16, or float32")
    if type(value["seed"]) is not int or value["seed"] < 0:
        raise ValueError("seed must be a non-negative integer")
    for field in ("trust_remote_code", "apply_chat_template"):
        if type(value[field]) is not bool:
            raise ValueError(f"{field} must be a boolean")
    return UtilityConfig(**{**value, "model_name_or_path": model_id, "tasks": tuple(tasks.values())})


def utility_profile(base: dict, spec: ModelSpec) -> dict:
    """Keep the same benchmark settings and pin the selected native model."""
    return {**base, "model_name_or_path": spec.model_id, "model_revision": spec.revision,
            "trust_remote_code": False}


def load_utility_config(path: str | Path) -> tuple[UtilityConfig, str]:
    """Load a config and return it with a stable SHA-256 fingerprint."""

    source = Path(path)
    raw = source.read_bytes()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid utility config JSON: {error.msg}") from error
    return parse_utility_config(value), hashlib.sha256(raw).hexdigest()


def build_lm_eval_commands(
    config: UtilityConfig,
    *,
    output_dir: str | Path,
    adapter_path: str | Path | None = None,
    merged_path: str | Path | None = None,
    python_executable: str = sys.executable,
    tokenizer_path: str | Path | None = None,
    model_parallel_gib: int | None = None,
    max_gen_toks: int | None = None,
    gen_kwargs: str | None = None,
) -> list[list[str]]:
    """Return one explicit, independently resumable command per task."""

    output = Path(output_dir)
    def argument(name, path):
        value = str(path)
        if not value or any(character in value for character in ",\n\r"):
            raise ValueError(f"{name} path must not be empty or contain commas/newlines")
        return f"{name}={value}"

    if merged_path is None:
        if Path(config.model_name_or_path).exists():
            raise ValueError("A local directory shadows the public model ID. Use --merged-path for a SecPO merge.")
        model_arguments = [f"pretrained={config.model_name_or_path}", f"revision={config.model_revision}"]
    else:
        if adapter_path is not None:
            raise ValueError("Cannot apply an adapter to an already merged model")
        root = Path(merged_path).expanduser().resolve(strict=True)
        manifest = json.loads((root / "merge_manifest.json").read_bytes())
        if (manifest.get("base_model"), manifest.get("base_revision")) != (config.model_name_or_path, config.model_revision):
            raise ValueError("Merged checkpoint does not match the configured base model and revision")
        model_arguments = [argument("pretrained", root)]
    # Qwen's template turns thinking on unless it is told not to.
    model_arguments.extend([f"dtype={config.dtype}", f"trust_remote_code={str(config.trust_remote_code).lower()}",
                            "enable_thinking=False"])
    if model_parallel_gib is not None:
        if type(model_parallel_gib) is not int or model_parallel_gib < 1:
            raise ValueError("model_parallel_gib must be a positive integer")
        model_arguments.extend(["parallelize=True", f"max_memory_per_gpu={model_parallel_gib * 2**30}"])
    for name, path in (("peft", adapter_path), ("tokenizer", tokenizer_path)):
        if path is not None:
            model_arguments.append(argument(name, path))

    common = [python_executable, "-m", "lm_eval", "--model", "hf", "--model_args", ",".join(model_arguments)]
    template = ["--apply_chat_template"] if config.apply_chat_template else []
    generation = {}
    if max_gen_toks is not None:
        if type(max_gen_toks) is not int or max_gen_toks < 1:
            raise ValueError("max_gen_toks must be a positive integer")
        generation["max_gen_toks"] = str(max_gen_toks)
    if gen_kwargs:
        if not re.fullmatch(r"\w+=[^,=\s]+(,\w+=[^,=\s]+)*", gen_kwargs):
            raise ValueError("gen_kwargs must look like NAME=VALUE,NAME=VALUE")
        # lm-eval accepts several length aliases and prioritizes one.
        # Normalize them so a task default cannot override the requested limit.
        for option in gen_kwargs.split(","):
            key, value = option.split("=", 1)
            if key == "max_length":
                raise ValueError("Use max_gen_toks for the answer length instead of max_length")
            if key in {"max_gen_toks", "max_new_tokens", "max_tokens", "max_completion_tokens"}:
                key = "max_gen_toks"
                if not re.fullmatch(r"[1-9]\d*", value):
                    raise ValueError("max_gen_toks must be a positive integer")
            if key in generation:
                raise ValueError(f"Give {key} only once")
            generation[key] = value

    commands = []
    for task in config.tasks:
        command = [
            *common, "--tasks", task.task, "--num_fewshot", str(task.num_fewshot),
            "--batch_size", config.batch_size, "--seed", str(config.seed),
            "--output_path", str(output / task.task), "--log_samples", *template,
        ]
        if task.fewshot_as_multiturn is not None:
            command.extend(["--fewshot_as_multiturn", str(task.fewshot_as_multiturn).lower()])
        # Explicit CLI values win. A task's limit and stop sequence must
        # never leak into the next command, including with model reuse.
        options = {}
        if task.max_gen_toks is not None:
            options["max_gen_toks"] = str(task.max_gen_toks)
        if task.stop_sequence is not None:
            options["until"] = json.dumps([task.stop_sequence])
        options.update(generation)
        if options:
            command.extend(["--gen_kwargs", ",".join(f"{k}={v}" for k, v in options.items())])
        commands.append(command)
    return commands


def _run_shared(commands):
    """Run the normal lm-eval CLI once per task in one isolated child process."""
    import torch
    from lm_eval.__main__ import cli_evaluate
    from lm_eval.api.registry import register_model
    from lm_eval.models.huggingface import HFLM

    model = settings = None

    @register_model("secpo_hf")
    class SharedHF(HFLM):
        # Keep the normal harness tokenizer, KV cache, stop rules and decoding.
        # Disable autograd bookkeeping only while generating answers.
        @torch.inference_mode()
        def generate_until(self, *args, **kwargs):
            return super().generate_until(*args, **kwargs)

        @classmethod
        def create_from_arg_obj(cls, arg_dict, additional_config=None):
            nonlocal model, settings
            identity = dict(arg_dict), dict(additional_config or {})
            if model is None:
                model = super().create_from_arg_obj(*identity)
                settings = identity
            elif settings != identity:
                raise ValueError("Cannot reuse a model with different loading options")
            # Batch limits depend on prompt lengths, so detect them afresh.
            model.batch_sizes.clear()
            return model

    original = sys.argv
    try:
        for command in commands:
            # lm-eval parses sys.argv. Keep its per-task seeds, few-shot
            # overrides, tracker, output paths and sample logging intact.
            sys.argv = ["lm_eval", "run", *command[3:]]
            sys.argv[sys.argv.index("--model") + 1] = "secpo_hf"
            cli_evaluate()
    finally:
        sys.argv = original


def _parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    execution_options(result)
    weights = result.add_mutually_exclusive_group()
    weights.add_argument("--adapter-path", type=Path)
    weights.add_argument("--merged-path", type=Path, help="SecPO merge directory with a matching base revision")
    placement = result.add_mutually_exclusive_group()
    placement.add_argument("--model-parallel-gib", type=int,
                           help="Split the model across visible GPUs with this weight budget per GPU in GiB")
    placement.add_argument("--device", help="Optional lm-eval device, e.g. cpu")
    result.add_argument("--reuse-model", action="store_true",
                        help="Run the tasks in one isolated process, loading model weights once")
    result.add_argument("--tokenizer-path", type=Path, help="Optional tokenizer directory, e.g. tokenizer-compat")
    result.add_argument("--max-gen-toks", type=int,
                        help="Override every task's answer limit in new tokens. Otherwise use the config, then lm-eval.")
    result.add_argument("--gen-kwargs", metavar="NAME=VALUE,...",
                        help="More generation settings, e.g. do_sample=True,temperature=0.7. By default the task decides")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config, fingerprint = load_utility_config(args.config)
    if args.execute:
        environment = build_subprocess_environment(
            pass_env=tuple(args.pass_env), require_pass_env=True,
            overrides={"HF_HUB_DISABLE_TELEMETRY": "1", "DISABLE_TELEMETRY": "1"},
        )
    qwen4 = MODELS["qwen4_35b_a3b"]
    if config.model_name_or_path == qwen4.model_id and args.tokenizer_path is None and args.merged_path is None:
        if args.execute:
            with isolated_environment(environment):
                args.tokenizer_path = compatibility_tokenizer_dir(qwen4, config.model_revision)
        else:
            print("Qwen4 execution resolves tokenizer-compat at the configured revision. "
                  "Pass --tokenizer-path to include a local directory in the preview.")
    commands = build_lm_eval_commands(
        config,
        output_dir=args.output_dir,
        adapter_path=args.adapter_path, merged_path=args.merged_path, tokenizer_path=args.tokenizer_path,
        model_parallel_gib=args.model_parallel_gib,
        max_gen_toks=args.max_gen_toks, gen_kwargs=args.gen_kwargs,
    )
    print(f"utility_config_sha256={fingerprint}")
    for command in commands:
        if args.device:
            command.extend(["--device", args.device])
        print(shlex.join(command))
    if args.reuse_model:
        print("Shared model enabled. The commands above also work for separate task retries.")
    if not args.execute:
        return 0

    if args.reuse_model:
        environment.setdefault("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
        subprocess.run([sys.executable, "-m", "secpo.evaluation.lm_eval_utility", "--shared-worker"],
                       input=json.dumps(commands), text=True, check=True, env=environment)
    else:
        for command in commands:
            subprocess.run(command, check=True, env=environment)
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--shared-worker"]:
        _run_shared(json.load(sys.stdin))
    else:
        raise SystemExit(main())
