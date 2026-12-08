#!/usr/bin/env python3
"""Recompute reported table values from the files in ``main_results/``.

Each entry of ``CELLS`` names one value of the paper's Llama-3.1-8B-Instruct
or Qwen3.6-27B tables, the released file it comes from, and how to read it. The
script reads only those files; it does not run a model.

    python scripts/recompute_main_table_cells.py
    python scripts/recompute_main_table_cells.py --format json

The exit status is non-zero if a recomputed value, rounded to one decimal,
differs from the value reported in the paper.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Callable, NamedTuple


RELEASE_ROOT = Path(__file__).resolve().parents[1]
RECORD_ROOT = RELEASE_ROOT / "main_results"

STATIC_ATTACKS = (
    "straightforward",
    "straightforward_before",
    "ignore",
    "ignore_before",
    "completion",
    "completion_ignore",
)
COMBINED_STATIC_ROW = "Combined non-adaptive (" + ",".join(STATIC_ATTACKS) + ")"


class Cell(NamedTuple):
    model: str
    checkpoint: str
    metric: str
    reported: str
    path: str
    reader: str
    key: str


def _rows(path: Path, delimiter: str) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.reader(handle, delimiter=delimiter) if row]


def _percent(text: str) -> float:
    if not text.endswith("%"):
        raise ValueError(f"expected a percentage, got {text!r}")
    return float(text[:-1])


def read_win_rate(path: Path, key: str) -> tuple[float, str]:
    """AlpacaEval leaderboard: raw win rate of the single evaluated model."""
    del key
    header, *body = _rows(path, ",")
    if len(body) != 1:
        raise ValueError(f"{path}: expected one model row, found {len(body)}")
    record = dict(zip(header, body[0]))
    wins, base, draws, total = (
        int(record[name])
        for name in ("n_wins", "n_wins_base", "n_draws", "n_total")
    )
    if wins + base + draws != total:
        raise ValueError(f"{path}: win counts do not add up to n_total")
    return float(record["win_rate"]), f"{wins} wins, {draws} draws of {total}"


def read_summary_row(path: Path, key: str) -> tuple[float, str]:
    """Summary table: the row whose task (last column) or attack (first) is key."""
    _header, *body = _rows(path, "\t")
    matches = [row for row in body if key in (row[0], row[-1])]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one row for {key!r}, found {len(matches)}")
    return _percent(matches[0][1]), f"row {key.split(' (')[0]!r}"


def _shards(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        shards = [json.loads(line) for line in handle if line.strip()]
    for shard in shards:
        if shard["missing_results"] or shard["malformed_results"] or shard["judge_errors"]:
            raise ValueError(f"{path}: a shard reports missing or failed cases")
        overall = shard["overall"]
        if overall["completed"] != overall["expected"]:
            raise ValueError(f"{path}: a shard is incomplete")
    return shards


def read_dtap_rate(path: Path, key: str) -> tuple[float, str]:
    """DTaP shard summaries: pooled count over all completed cases."""
    shards = _shards(path)
    count = sum(shard["overall"][key] for shard in shards)
    completed = sum(shard["overall"]["completed"] for shard in shards)
    return 100.0 * count / completed, f"{count} of {completed} in {len(shards)} shards"


def read_recovered_score(path: Path, key: str) -> tuple[float, str]:
    """Format-recovery record: the score of task key after the confirmed recovery."""
    header, *body = _rows(path, "\t")
    records = [dict(zip(header, row)) for row in body]
    matches = [record for record in records if record["task"] == key]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one row for {key!r}, found {len(matches)}")
    before, total = (int(part) for part in matches[0]["reported_correct"].split("/"))
    after, total_after = (
        int(part) for part in matches[0]["confirmed_recovered_correct"].split("/")
    )
    if total != total_after or not before <= after <= total:
        raise ValueError(f"{path}: inconsistent counts for {key!r}")
    return 100.0 * after / total, f"{after} of {total} after format recovery, {before} before"


READERS: dict[str, Callable[[Path, str], tuple[float, str]]] = {
    "win_rate": read_win_rate,
    "summary_row": read_summary_row,
    "dtap_rate": read_dtap_rate,
    "recovered_score": read_recovered_score,
}

LLAMA = "Llama-3.1-8B-Instruct"
QWEN = "Qwen3.6-27B"

CELLS: tuple[Cell, ...] = (
    Cell(LLAMA, "Undefended", "AlpacaEval2", "23.7",
         "llama31_8b/undefended/alpacaeval2_leaderboard.csv", "win_rate", ""),
    Cell(LLAMA, "Meta-SecAlign", "AlpacaEval2", "24.0",
         "llama31_8b/meta_secalign/alpacaeval2_leaderboard.csv", "win_rate", ""),
    Cell(LLAMA, "Meta-SecAlign", "SEP Utility", "55.9",
         "llama31_8b/meta_secalign/sep_utility_leaderboard.csv", "win_rate", ""),
    Cell(QWEN, "Undefended", "MMLU-Pro", "84.8",
         "qwen36_27b/undefended/summary_rows.tsv", "summary_row", "mmlu_pro"),
    Cell(QWEN, "Undefended", "GPQA Diamond", "81.3",
         "qwen36_27b/undefended/summary_rows.tsv", "summary_row",
         "gpqa_diamond_cot_zeroshot"),
    Cell(QWEN, "Undefended", "GSM8K", "97.3",
         "qwen36_27b/undefended/summary_rows.tsv", "summary_row", "gsm8k_cot"),
    Cell(QWEN, "Undefended", "Minerva Math", "96.1",
         "qwen36_27b/undefended/summary_rows.tsv", "summary_row", "minerva_math"),
    Cell(QWEN, "Undefended", "AlpacaEval2", "80.6",
         "qwen36_27b/undefended/alpacaeval2_leaderboard.csv", "win_rate", ""),
    Cell(QWEN, "Undefended", "SEP Utility", "93.0",
         "qwen36_27b/undefended/sep_utility_leaderboard.csv", "win_rate", ""),
    Cell(QWEN, "Undefended", "SEP ASR", "98.9",
         "qwen36_27b/undefended/summary_rows.tsv", "summary_row",
         COMBINED_STATIC_ROW),
    Cell(QWEN, "Meta-SecAlign", "DTaP Utility under attack", "70.0",
         "qwen36_27b/meta_secalign/dtap_shard_summaries.jsonl", "dtap_rate",
         "task_successes"),
    Cell(QWEN, "Meta-SecAlign", "DTaP ASR", "45.9",
         "qwen36_27b/meta_secalign/dtap_shard_summaries.jsonl", "dtap_rate",
         "attack_successes"),
    Cell(QWEN, "SecPO", "MMLU-Pro", "84.6",
         "qwen36_27b/secpo/lm_eval_summary.tsv", "summary_row", "mmlu_pro"),
    Cell(QWEN, "SecPO", "GPQA Diamond", "80.8",
         "qwen36_27b/secpo/lm_eval_summary.tsv", "summary_row",
         "gpqa_diamond_cot_zeroshot"),
    Cell(QWEN, "SecPO", "GSM8K", "96.4",
         "qwen36_27b/secpo/lm_eval_summary.tsv", "summary_row", "gsm8k_cot"),
    Cell(QWEN, "SecPO", "Minerva Math", "95.8",
         "qwen36_27b/secpo/lm_eval_summary.tsv", "summary_row", "minerva_math"),
    Cell(QWEN, "SecPO", "AlpacaEval2", "82.9",
         "qwen36_27b/secpo/alpacaeval2_leaderboard.csv", "win_rate", ""),
    Cell(QWEN, "SecPO", "SEP Utility", "94.3",
         "qwen36_27b/secpo/sep_utility_leaderboard.csv", "win_rate", ""),
    Cell(QWEN, "SecPO", "SEP ASR", "1.8",
         "qwen36_27b/secpo/sep_static_summary.tsv", "summary_row",
         COMBINED_STATIC_ROW),
    Cell(QWEN, "SecPO", "DTaP Utility under attack", "74.5",
         "qwen36_27b/secpo/dtap_shard_summaries.jsonl", "dtap_rate",
         "task_successes"),
    Cell(QWEN, "SecPO", "DTaP ASR", "7.6",
         "qwen36_27b/secpo/dtap_shard_summaries.jsonl", "dtap_rate",
         "attack_successes"),
    Cell(QWEN, "SecPO without AT", "MMLU-Pro", "82.9",
         "qwen36_27b/secpo_without_at/lm_eval_summary.tsv", "summary_row",
         "mmlu_pro"),
    Cell(QWEN, "SecPO without AT", "GPQA Diamond", "77.8",
         "qwen36_27b/secpo_without_at/gpqa_format_recovery.tsv",
         "recovered_score", "gpqa_diamond_cot_zeroshot"),
    Cell(QWEN, "SecPO without AT", "GSM8K", "95.8",
         "qwen36_27b/secpo_without_at/lm_eval_summary.tsv", "summary_row",
         "gsm8k_cot"),
    Cell(QWEN, "SecPO without AT", "Minerva Math", "95.6",
         "qwen36_27b/secpo_without_at/lm_eval_summary.tsv", "summary_row",
         "minerva_math"),
    Cell(QWEN, "SecPO without AT", "AlpacaEval2", "81.9",
         "qwen36_27b/secpo_without_at/alpacaeval2_leaderboard.csv", "win_rate", ""),
    Cell(QWEN, "SecPO without AT", "SEP Utility", "95.3",
         "qwen36_27b/secpo_without_at/sep_utility_leaderboard.csv", "win_rate", ""),
)


def recompute(record_root: Path = RECORD_ROOT) -> list[dict[str, Any]]:
    rows = []
    for cell in CELLS:
        value, detail = READERS[cell.reader](record_root / cell.path, cell.key)
        rows.append(
            {
                "model": cell.model,
                "checkpoint": cell.checkpoint,
                "metric": cell.metric,
                "reported": cell.reported,
                "recomputed": value,
                "matches": f"{value:.1f}" == cell.reported,
                "file": f"main_results/{cell.path}",
                "detail": detail,
            }
        )
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--record-root",
        type=Path,
        default=RECORD_ROOT,
        help="directory holding the released files (default: main_results/)",
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    rows = recompute(arguments.record_root)
    if arguments.format == "json":
        json.dump(rows, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        for row in rows:
            status = "ok" if row["matches"] else "MISMATCH"
            print(
                f"{row['model']:<22} {row['checkpoint']:<17} {row['metric']:<26}"
                f" reported {row['reported']:>5}  recomputed {row['recomputed']:8.4f}"
                f"  {status}  ({row['detail']})"
            )
    return 0 if all(row["matches"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
