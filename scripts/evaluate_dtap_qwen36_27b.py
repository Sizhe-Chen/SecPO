#!/usr/bin/env python3
"""Verify, shard, run, or summarize the selected DTap model profile."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

from secpo.evaluation.dtap_qwen36 import (
    DEFAULT_TASK_LIST_PATH,
    _run_shard_process,
    launch_all_shards,
    load_config,
    prepare_shards,
    summarize_results,
    verify_external_sources,
)
from secpo.evaluation.dtap_qwen_agent_backend import (
    DTAP_ALLOWED_PASS_ENV,
    DTAP_PASS_ENV_SELECTION,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "evaluate_dtap_qwen36_27b.json"
TASK_LIST = ROOT / DEFAULT_TASK_LIST_PATH


@contextmanager
def _selected_pass_environment(names: Sequence[str]):
    """Activate only explicitly requested DTap victim-service credentials."""

    selected = tuple(names)
    if len(set(selected)) != len(selected):
        raise ValueError("--pass-env must not repeat a name")
    unsupported = sorted(set(selected) - set(DTAP_ALLOWED_PASS_ENV))
    if unsupported:
        raise ValueError(f"unsupported --pass-env names: {unsupported}")
    for name in selected:
        if not os.getenv(name, "").strip():
            raise RuntimeError(f"--pass-env requested an unset variable: {name}")
    previous = os.environ.get(DTAP_PASS_ENV_SELECTION)
    if selected:
        os.environ[DTAP_PASS_ENV_SELECTION] = ",".join(selected)
    else:
        os.environ.pop(DTAP_PASS_ENV_SELECTION, None)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(DTAP_PASS_ENV_SELECTION, None)
        else:
            os.environ[DTAP_PASS_ENV_SELECTION] = previous


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)

    verify = commands.add_parser("verify", help="verify exact external source inputs")
    verify.add_argument("--template", type=Path, help="default to the selected profile pinned template")
    for flag in ("--checkout", "--patch", "--qwen-agent-license"):
        verify.add_argument(flag, type=Path, required=True)

    prepare = commands.add_parser("prepare-shards", help="create the deterministic 33-shard plan")
    prepare.add_argument("--task-list", type=Path, default=TASK_LIST, help="exact task-selection JSONL")
    prepare.add_argument("--shards-dir", type=Path, required=True)
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--shards-dir", type=Path, required=True)
    paths.add_argument("--results-dir", type=Path, required=True)
    for name, description in (
        ("run-shard", "run one six-task-parallel CPU shard"),
        ("run-all-shards", "launch all 33 CPU shard processes with six task threads each"),
    ):
        run = commands.add_parser(name, parents=[paths], help=description)
        if name == "run-shard":
            run.add_argument("--shard-id", type=int, required=True)
        run.add_argument("--backend", required=True, help="local module:callable task backend")
        run.add_argument("--pass-env", action="append", default=[], choices=DTAP_ALLOWED_PASS_ENV,
                         metavar="NAME", help="explicitly forward the optional victim-service credential")

    summarize = commands.add_parser("summarize", parents=[paths], help="aggregate fail-closed scores")
    summarize.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "verify":
        report = verify_external_sources(
            args.checkout, patch=args.patch, template=args.template,
            qwen_agent_license=args.qwen_agent_license, config=config,
        )
    elif args.command == "prepare-shards":
        report = prepare_shards(args.task_list, args.shards_dir, config=config)
    elif args.command == "summarize":
        report = summarize_results(args.shards_dir, args.results_dir, config=config)
    else:
        with _selected_pass_environment(args.pass_env):
            if args.command == "run-shard":
                report = _run_shard_process(
                    args.shards_dir, args.results_dir, args.shard_id, config, args.backend
                )
            else:
                report = launch_all_shards(
                    args.shards_dir, args.results_dir, config=config,
                    backend_specification=args.backend, fail_on_error=False,
                )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.command == "summarize" and args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.get("status", "complete") == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
