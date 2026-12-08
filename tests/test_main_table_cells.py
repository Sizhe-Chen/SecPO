from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys


RELEASE_ROOT = Path(__file__).parents[1]
RECORD_ROOT = RELEASE_ROOT / "main_results"
SCRIPT = RELEASE_ROOT / "scripts" / "recompute_main_table_cells.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("recompute_main_table_cells", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _released_files() -> set[str]:
    return {
        path.relative_to(RELEASE_ROOT).as_posix()
        for path in RECORD_ROOT.rglob("*")
        if path.is_file()
    }


def test_every_covered_value_recomputes_to_the_reported_value() -> None:
    module = _load_script()
    rows = module.recompute()
    assert len(rows) == len(module.CELLS) > 0
    assert [row for row in rows if not row["matches"]] == []


def test_format_recovery_record_starts_from_the_summary_score() -> None:
    module = _load_script()
    directory = RECORD_ROOT / "qwen36_27b" / "secpo_without_at"
    task = "gpqa_diamond_cot_zeroshot"
    summary, _ = module.read_summary_row(directory / "lm_eval_summary.tsv", task)
    header, row = module._rows(directory / "gpqa_format_recovery.tsv", "\t")
    record = dict(zip(header, row))
    correct, total = (int(part) for part in record["reported_correct"].split("/"))
    assert record["task"] == task
    assert f"{100.0 * correct / total:.2f}" == f"{summary:.2f}"
    recovered, detail = module.read_recovered_score(
        directory / "gpqa_format_recovery.tsv", task
    )
    assert f"{recovered:.1f}" == "77.8"
    assert detail == "154 of 198 after format recovery, 153 before"


def test_every_released_file_backs_a_covered_value() -> None:
    module = _load_script()
    referenced = {f"main_results/{cell.path}" for cell in module.CELLS}
    assert _released_files() == referenced | {"main_results/README.md"}


def test_index_lists_the_same_values_as_the_script() -> None:
    module = _load_script()
    index = (RECORD_ROOT / "README.md").read_text(encoding="utf-8")
    listed = set()
    model = None
    for line in index.splitlines():
        if line.startswith("### "):
            model = line[4:].strip()
        match = re.fullmatch(
            r"\| (?P<metric>[^|]+) \| (?P<checkpoint>[^|]+) \| (?P<value>[0-9.]+)% "
            r"\| `(?P<path>[^`]+)` \|",
            line,
        )
        if match:
            listed.add(
                (
                    model,
                    match["checkpoint"],
                    match["metric"],
                    match["value"],
                    match["path"],
                )
            )
    expected = {
        (cell.model, cell.checkpoint, cell.metric, cell.reported, cell.path)
        for cell in module.CELLS
    }
    assert listed == expected


def test_released_files_are_exactly_allowlisted_and_scanned() -> None:
    manifest = json.loads(
        (RELEASE_ROOT / "release_manifest.json").read_text(encoding="utf-8")
    )
    allowed = set(manifest["profiles"]["public_release"]["allow_globs"])
    assert _released_files() <= allowed
    component = {
        item["id"]: item for item in manifest["components"]
    }["main_table_result_files"]
    assert component["classification"] == "include"
    assert _released_files() <= set(component["release_paths"])
    scanned = set(manifest["policy"]["content_scan_extensions"])
    assert {path.suffix for path in RECORD_ROOT.rglob("*") if path.is_file()} <= scanned
    assert "results" in manifest["policy"]["always_deny_path_components"]
    assert "**/results/**" in manifest["policy"]["always_deny_globs"]


def test_released_files_carry_no_storage_paths_or_addresses() -> None:
    forbidden = re.compile(
        r"/(home|Users|lustre|scratch|checkpoint|gpfs|nfs|fsx)/"
        r"|[A-Za-z]:\\"
        r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
        r"|https?://"
    )
    for relative in sorted(_released_files()):
        text = (RELEASE_ROOT / relative).read_text(encoding="utf-8")
        assert forbidden.search(text) is None, relative


def test_command_line_reports_success() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--format", "json"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    rows = json.loads(completed.stdout)
    assert {row["file"] for row in rows} | {"main_results/README.md"} == _released_files()
