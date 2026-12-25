#!/usr/bin/env python3
"""Verify the pinned AgentDyn checkout and run a selected model profile."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

from secpo.evaluation.agentdyn_qwen36 import (
    build_benchmark_commands,
    load_config,
    required_vllm_server_arguments,
    runtime_environment,
    verify_agentdyn_checkout,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "evaluate_agentdyn_qwen36_27b.json"
DEFAULT_PATCH = ROOT / "third_party" / "patches" / "agentdyn.patch"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--patch", type=Path, default=DEFAULT_PATCH)
    parser.add_argument("--template", type=Path, help="defaults to the selected profile template")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("verify")
    run = subparsers.add_parser("run")
    run.add_argument("--log-dir", type=Path, required=True)
    run.add_argument("--suite", action="append")
    run.add_argument("--attack", action="append")
    run.add_argument("--execute", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    verified = verify_agentdyn_checkout(args.checkout, patch=args.patch, template=args.template, config=config)
    server_arguments = required_vllm_server_arguments(config, template=args.template)
    report = {"required_vllm_server_arguments": server_arguments, "upstream": verified}
    if args.command == "run":
        log_dir = args.log_dir.expanduser().resolve()  # the benchmark runs in the checkout's folder
        commands = build_benchmark_commands(
            config=config, log_dir=log_dir, suites=args.suite, attacks=args.attack,
        )
        report["commands"] = [
            {"attack": attack, "command": command} for attack, command in commands
        ]
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.command == "verify":
        return 0
    if args.execute:
        # AgentDyn files the results of every model under "local" and reuses what it finds there.
        settings, marker = json.loads(args.config.read_text(encoding="utf-8")), log_dir / "secpo_config.json"
        if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) != settings:
            raise SystemExit(f"{log_dir} holds the results of another configuration. Choose a new --log-dir.")
        log_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        environment = runtime_environment(config)
        checkout = args.checkout.expanduser().resolve()
        environment.update(
            AGENTDYN_CHECKOUT=str(checkout),
            PYTHONPATH=os.pathsep.join(map(str, (ROOT / "src", checkout / "src"))),
            PYTHONSAFEPATH="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for _attack, command in commands:
            subprocess.run(command, check=True, cwd=checkout, env=environment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
