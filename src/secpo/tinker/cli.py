"""Command line: ``secpo-train-tinker --config CONFIG [--preflight-only]``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from .config import load_tinker_config, parse_tinker_config
from .runner import run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train SecPO or DPO (MetaSecAlign) LoRA adapters on Tinker."
    )
    parser.add_argument("--config", type=Path, required=True, help="JSON run configuration")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate and tokenize every record and plan batches without contacting Tinker",
    )
    parser.add_argument("--model", help="Registered model id or alias. Also selects data and output paths.")
    parser.add_argument("--prefetch-reference", action=argparse.BooleanOptionalAction, default=None,
                        help="Overlap one frozen batch with a policy update. Can bill one extra batch on failure.")
    parser.add_argument("--data-file", help="Override data_file")
    parser.add_argument("--expected-records", type=int,
                        help="Verify this many prepared pairs before applying the prompt filter")
    parser.add_argument("--output-dir", help="Override output_dir")
    parser.add_argument("--max-steps", type=int, help="Override max_steps, e.g. for a short smoke run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_tinker_config(args.config, model=args.model)
    overrides = {
        key: value for key, value in vars(args).items()
        if value is not None and key in (
            "data_file", "expected_records", "output_dir", "max_steps", "prefetch_reference"
        )
    }
    if overrides:
        config = parse_tinker_config({**asdict(config), **overrides})
    result = run_training(config, preflight_only=args.preflight_only)
    print(json.dumps({"preflight_only": args.preflight_only, **asdict(result)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
