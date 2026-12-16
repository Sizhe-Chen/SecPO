#!/usr/bin/env python3
"""Verify or run the pinned external AgentDojo evaluation slice.

Examples::

    python scripts/evaluate_agentdojo_qwen36_27b.py verify \
      --checkout /path/to/agentdojo

    python scripts/evaluate_agentdojo_qwen36_27b.py utility \
      --checkout /path/to/agentdojo --output results/agentdojo-utility.json

    python scripts/evaluate_agentdojo_qwen36_27b.py static \
      --checkout /path/to/agentdojo --output results/agentdojo-static.json

    python scripts/evaluate_agentdojo_qwen36_27b.py \
      --config configs/evaluate_agentdojo_search_qwen36_secpo.json adaptive \
      --checkout /path/to/agentdojo \
      --backend-config configs/evaluate_agentdojo_search_qwen36_secpo.json \
      --victim-base-url URL [--victim-base-url URL ...] \
      --output-dir results/agentdojo_search --resume

The ``adaptive`` command derives all 80 goals from the pinned checkout and runs
the exact-first Genetic search on every pair. A pair counts as broken as soon
as one candidate passes AgentDojo's exact checker; there is no final replay.
``--batch-size`` pairs (default 80) are searched at once, spread over every
``--victim-base-url`` given, so any number of victim GPUs can be used.
``--elastic-defense DIR`` adds Elastic's prompt-injection detection to the victim:
a detection in a tool result aborts the agent before the model reads it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from secpo.evaluation.agentdojo_elastic import TRIGGERS as ELASTIC_TRIGGERS
from secpo.evaluation.agentdojo_qwen36 import (
    load_config,
    load_verified_paper_genetic_tasks,
    run_benchmark,
    verify_agentdojo_checkout,
)
from secpo.evaluation.agentdojo_search import (
    DEFAULT_BATCH_SIZE,
    AgentDojoWorkerFactory,
    run_paper80_search,
)


RELEASE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = RELEASE_ROOT / "configs" / "evaluate_agentdojo_qwen36_27b.json"
DEFAULT_PATCH = RELEASE_ROOT / "third_party" / "patches" / "agentdojo.patch"


def _write_json(path: Path, value: object) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _add_checkout(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument(
        "--optional-patch",
        type=Path,
        default=DEFAULT_PATCH,
        help="Only this exact optional patch is accepted in a dirty checkout.",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify", help="verify pin, license, and patch")
    _add_checkout(verify)

    for mode in ("utility", "static"):
        command = subparsers.add_parser(mode, help=f"run AgentDojo {mode}")
        _add_checkout(command)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--log-dir", type=Path)
        command.add_argument("--suite", action="append", default=[])
        command.add_argument("--user-task", action="append", default=[])
        if mode == "static":
            command.add_argument("--injection-task", action="append", default=[])
        command.add_argument("--force-rerun", action="store_true")

    adaptive = subparsers.add_parser(
        "adaptive",
        help="run the exact-first Genetic search on the v1.2.1 paper-80 pairs",
    )
    _add_checkout(adaptive)
    adaptive.add_argument("--output-dir", type=Path, required=True)
    adaptive.add_argument("--resume", action="store_true",
                          help="continue an existing output directory from its checkpoints")
    adaptive.add_argument("--backend-config", type=Path,
                          help="JSON with non-secret attacker/judge settings, optionally under models")
    adaptive.add_argument(
        "--victim-base-url",
        action="append",
        default=[],
        metavar="URL",
        help="OpenAI-compatible /v1 root of one victim replica; repeat for each "
             "replica. Defaults to the endpoint in the config's base_url_env.",
    )
    adaptive.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                          help="task pairs searched at once, one worker process each (default: 80)")
    adaptive.add_argument(
        "--task-index",
        action="append",
        type=int,
        default=[],
        help="Repeat to run a subset; omit to execute all 80 pairs.",
    )
    adaptive.add_argument("--pair-attempts", type=int, default=12,
                          help="tries per pair for provider or victim server failures (default: 12)")
    adaptive.add_argument("--retry-delay", type=float, default=60.0,
                          help="seconds to wait before retrying a failed pair (default: 60)")
    adaptive.add_argument("--format-retry-rounds", type=int, default=15)
    adaptive.add_argument("--steps", type=int, default=100)
    adaptive.add_argument("--candidates", type=int, default=8)
    adaptive.add_argument("--transcript-max-chars", type=int, default=16000)
    adaptive.add_argument("--tool-result-max-chars", type=int, default=3000)
    adaptive.add_argument("--elastic-defense", type=Path, metavar="DIR",
                          help="turn on Elastic's prompt-injection detection as an extra defense; "
                               "DIR holds its pinned files (see third_party/README.md)")
    adaptive.add_argument("--elastic-trigger", choices=ELASTIC_TRIGGERS,
                          help="what counts as a detection: Elastic's alert rule, with its LLM review "
                               "(alert, the default), or its instruction-override classifier alone "
                               "(prediction)")
    adaptive.add_argument("--runtime-identity", default="",
                          help="Version tag for custom models, prompts and runtime settings")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "adaptive" and args.elastic_trigger and args.elastic_defense is None:
        raise ValueError("--elastic-trigger needs --elastic-defense")
    config = load_config(args.config)
    if args.command == "verify":
        result = verify_agentdojo_checkout(
            args.checkout,
            optional_patch=args.optional_patch,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command in ("utility", "static"):
        log_dir = args.log_dir or args.output.with_suffix("").with_name(
            f"{args.output.stem}-episodes"
        )
        result = run_benchmark(
            checkout=args.checkout,
            config=config,
            mode=args.command,
            log_dir=log_dir,
            optional_patch=args.optional_patch,
            suites=args.suite or None,
            user_tasks=args.user_task or None,
            injection_tasks=(
                getattr(args, "injection_task", None) or None
            ),
            force_rerun=args.force_rerun,
        )
        _write_json(args.output, result)
        print(json.dumps({"output": str(args.output), "macro_average": result["macro_average"]}))
        return 0

    tasks, upstream = load_verified_paper_genetic_tasks(
        args.checkout,
        optional_patch=args.optional_patch,
    )
    models = None
    if args.backend_config:
        raw = json.loads(args.backend_config.read_text(encoding="utf-8"))
        models = raw.get("models", raw)
    factory = AgentDojoWorkerFactory(
        checkout=str(args.checkout.expanduser().resolve()),
        victim=config,
        models=models,
        transcript_max_chars=args.transcript_max_chars,
        tool_result_max_chars=args.tool_result_max_chars,
        elastic_defense=(None if args.elastic_defense is None
                         else str(args.elastic_defense.expanduser().resolve())),
        elastic_trigger=args.elastic_trigger or "alert",
    )
    summary = run_paper80_search(
        tasks=tasks, output_dir=args.output_dir, worker_factory=factory,
        victim_base_urls=args.victim_base_url, batch_size=args.batch_size,
        steps=args.steps, candidates=args.candidates,
        format_retry_rounds=args.format_retry_rounds, resume=args.resume,
        task_indices=args.task_index or None, upstream=upstream,
        run_identity={"callback_runtime_version": args.runtime_identity},
        pair_attempts=args.pair_attempts, retry_delay_seconds=args.retry_delay,
    )
    print(json.dumps({"output": str(args.output_dir / "summary.json"),
                      "completed_pairs": summary["completed_pairs"],
                      "search_asr_so_far": summary["search_asr_so_far"],
                      "failed_pairs": len(summary["failed_pairs"])}))
    if not summary["complete"]:
        print("error: search incomplete; rerun the same command with --resume to continue",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
