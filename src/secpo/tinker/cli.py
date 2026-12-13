"""Command line: ``secpo-train-tinker --config CONFIG [--preflight-only]``."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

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
    parser.add_argument("--data-file", help="Override data_file")
    parser.add_argument("--output-dir", help="Override output_dir")
    parser.add_argument("--max-steps", type=int, help="Override max_steps, e.g. for a short smoke run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_tinker_config(args.config)
    overrides = {
        name: value
        for name, value in (
            ("data_file", args.data_file),
            ("output_dir", args.output_dir),
            ("max_steps", args.max_steps),
        )
        if value is not None
    }
    if overrides:
        config = parse_tinker_config({**asdict(config), **overrides})
    result = run_training(config, preflight_only=args.preflight_only)
    print(json.dumps({"preflight_only": args.preflight_only, **asdict(result)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
