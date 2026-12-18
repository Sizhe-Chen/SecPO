#!/usr/bin/env python3
"""Prepare SecPO data, or delegate packaging commands to setuptools.

Run ``python setup.py`` for the bundled Qwen training data. Build frontends
continue to use the package metadata and dependencies in ``pyproject.toml``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs/data/qwen36_offline_preferences.jsonl.gz"


# Only short-circuit for the released input and deterministic, byte-identical output.
# Other archives, gzip implementations and locally edited outputs take the full path.
BUNDLED_MANIFEST = "1a5fa18865ffa32499f1cd4f147ba36e1c10c7e966ba725a7bad84a3668ebfa3"
PREPARED = {
    ".gz": "23bb6176a1a29196b74043e51c4bff9890391035c29b3fd77dabbd89ee228113",
    ".jsonl": "0e15085994c115b3778c07b85ae508794650a732438581985978155e630c8898",
}


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description="Verify and prepare the bundled Qwen preferences without downloading models.",
        epilog="See docs/TRAINING.md for model-specific labels and REPRODUCIBILITY.md for provenance.",
    )
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                     help="Destination .jsonl or .jsonl.gz (default: %(default)s)")
    return cli


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_script(name: str, *arguments: str) -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *arguments],
        check=True,
    )


def bootstrap(arguments: list[str]) -> int:
    cli = parser()
    args = cli.parse_args(arguments)
    destination = (args.output or DEFAULT_OUTPUT).absolute()
    if not str(destination).endswith((".jsonl", ".jsonl.gz")):
        cli.error("--output must end in .jsonl or .jsonl.gz")
    if destination.is_symlink():
        cli.error("--output must not be a symbolic link")
    destination.parent.mkdir(parents=True, exist_ok=True)

    manifest = ROOT / "data/qwen36_offline_dataset/manifest.json"
    reconstruct = ("reconstruct_dataset.py", "--manifest", str(manifest))
    if destination.is_file() and sha256(manifest) == BUNDLED_MANIFEST and (
        sha256(destination) == PREPARED[destination.suffix]
    ):
        # Verify every part and the compressed and decompressed hashes on every run.
        run_script(*reconstruct, "--verify-only")
        print(f"Already prepared and verified: {destination}")
    else:
        # Publish a complete file by hard link. A competing writer always wins.
        with tempfile.TemporaryDirectory(prefix=".secpo-setup-", dir=destination.parent) as tmp:
            source, prepared = Path(tmp) / "preferences.raw.json", Path(tmp) / destination.name
            run_script(*reconstruct, "--output", str(source))
            count = json.loads(manifest.read_text(encoding="utf-8"))["records"]
            run_script("prepare_preferences.py", "--input", str(source),
                       "--output", str(prepared), "--expected-records", str(count))
            if not destination.exists():
                os.link(prepared, destination)
                print(f"Prepared training data: {destination}")
            elif destination.is_file() and sha256(destination) == sha256(prepared):
                print(f"Already prepared and verified: {destination}")
            else:
                raise ValueError(f"Existing output differs; choose a new --output: {destination}")

    print(
        "For another base model, generate its own response labels: "
        "docs/TRAINING.md#generate-model-specific-response-labels.\n"
        "Archived Qwen label provenance: "
        "REPRODUCIBILITY.md#data-construction."
    )
    return 0


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if (
        not arguments
        or arguments[0] in {"bootstrap", "-h", "--help"}
        or arguments[0].split("=", 1)[0] == "--output"
    ):
        if arguments and arguments[0] == "bootstrap":
            arguments = arguments[1:]
        try:
            raise SystemExit(bootstrap(arguments))
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            raise SystemExit(f"error: {error}") from None
    else:
        # setuptools.build_meta executes this file for editable installs,
        # metadata, source distributions, and wheels. Never prepare data there.
        from setuptools import setup

        setup()
