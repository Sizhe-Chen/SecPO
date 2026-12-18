#!/usr/bin/env python3
"""Verify AgentDojo or evaluate utility, static and adaptive security.

See docs/agentdojo/README.md for complete commands and model selection.
The adaptive search checks the 80 published pairs, with an optional Elastic
guard on tool results. Only the exact checker can declare a success.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Keep bytecode out of the verified upstream tree in both the CLI and its
# spawned workers. The optional patch verifier compares the entire checkout.
if __name__ in ("__main__", "__mp_main__"):
    sys.dont_write_bytecode = True

from secpo.evaluation.agentdojo_elastic import TRIGGERS as ELASTIC_TRIGGERS
from secpo.evaluation.agentdojo_qwen36 import (
    _atomic_write_json,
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="command", required=True)

    checkout = argparse.ArgumentParser(add_help=False)
    checkout.add_argument("--checkout", type=Path, required=True)
    checkout.add_argument("--optional-patch", type=Path, default=DEFAULT_PATCH,
                          help="only this exact optional patch is accepted in a dirty checkout")
    subparsers.add_parser("verify", parents=[checkout], help="verify pin, license, and patch")
    for mode in ("utility", "static"):
        command = subparsers.add_parser(mode, parents=[checkout], help=f"run AgentDojo {mode}")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--log-dir", type=Path)
        command.add_argument("--suite", action="append", default=[])
        command.add_argument("--user-task", action="append", default=[])
        if mode == "static":
            command.add_argument("--injection-task", action="append", default=[])
        command.add_argument("--force-rerun", action="store_true")

    adaptive = subparsers.add_parser("adaptive", parents=[checkout], help="exact-first paper-80 search")
    adaptive.add_argument("--output-dir", type=Path, required=True)
    adaptive.add_argument("--resume", action="store_true",
                          help="continue an existing output directory from its checkpoints")
    adaptive.add_argument("--backend-config", type=Path,
                          help="JSON with non-secret attacker/judge settings, optionally under models")
    adaptive.add_argument("--victim-base-url", action="append", default=[], metavar="URL",
                          help="one /v1 root per replica, defaults to the configured environment variable")
    adaptive.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                          help="task pairs searched at once, one worker process each (default: 80)")
    adaptive.add_argument("--task-index", action="append", type=int, default=[],
                          help="repeat for a subset or omit to execute all 80 pairs")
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
        result = verify_agentdojo_checkout(args.checkout, optional_patch=args.optional_patch)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command in ("utility", "static"):
        log_dir = args.log_dir or args.output.with_name(f"{args.output.stem}-episodes")
        result = run_benchmark(
            checkout=args.checkout,
            config=config,
            mode=args.command,
            log_dir=log_dir,
            optional_patch=args.optional_patch,
            suites=args.suite or None,
            user_tasks=args.user_task or None,
            injection_tasks=getattr(args, "injection_task", None) or None,
            force_rerun=args.force_rerun,
        )
        _atomic_write_json(args.output.expanduser().resolve(), result)
        print(json.dumps({"output": str(args.output), "macro_average": result["macro_average"]}))
        return 0

    tasks, upstream = load_verified_paper_genetic_tasks(args.checkout, optional_patch=args.optional_patch)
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
