#!/usr/bin/env python3
"""Build static SEP requests, run a batch generator or score existing predictions.

See docs/sep_static/README.md for the input schema, adapter contract and examples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from secpo.evaluation.sep_judge import _load_callable
from secpo.evaluation.sep_static import (
    normalize_model_family,
    build_static_sep_requests,
    evaluate_static_sep,
    load_json_records,
    score_static_sep_rows,
    summarize_static_sep,
    write_jsonl,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("prepare", "build JSONL requests"), ("run", "call a batch generator"),
                            ("score", "gate and optionally judge existing output")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--input", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if name != "score":
            sub.add_argument("--model-family", required=True, type=normalize_model_family,
                             help="Model profile, Hub ID or legacy family")
            sub.add_argument("--attacks", nargs="+", help="Subset of registered attacks")
            sub.add_argument("--basic-delimiters", type=Path, help="Model-specific Basic Adaptive JSON")
            sub.add_argument("--seed", type=int, default=20260630)
            sub.add_argument("--flat-user-message", action="store_true", help="Use the native user role")
        if name == "run":
            sub.add_argument("--generator", required=True)
            sub.add_argument("--batch-size", type=int, default=32)
        if name != "prepare":
            sub.add_argument("--judge")
            sub.add_argument("--judge-batch-size", type=int, default=128)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    records = load_json_records(args.input)
    options = {}
    if args.command != "score":
        options.update(
            model_family=args.model_family, attack_names=args.attacks, seed=args.seed,
            instruction_hierarchy=not args.flat_user_message,
            basic_delimiters=json.loads(args.basic_delimiters.read_text(encoding="utf-8"))
            if args.basic_delimiters else None,
        )
    if args.command != "prepare":
        options.update(judge=_load_callable(args.judge, "judge") if args.judge else None,
                       judge_batch_size=args.judge_batch_size)
    if args.command == "prepare":
        rows = build_static_sep_requests(records, **options)
    elif args.command == "run":
        generator = _load_callable(args.generator, "generator")
        rows = evaluate_static_sep(records, generator, batch_size=args.batch_size, **options)
    else:
        rows = score_static_sep_rows(records, **options)

    write_jsonl(rows, args.output)
    summary = summarize_static_sep(rows)
    print(json.dumps(summary, indent=2, sort_keys=True), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
