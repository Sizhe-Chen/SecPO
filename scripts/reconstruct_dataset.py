#!/usr/bin/env python3
"""Verify and reconstruct the split, deterministic Qwen dataset archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path
import re
from typing import Any, BinaryIO
import zlib


if __name__ == "__main__" and not __package__:
    import prepare_preferences as preferences
else:
    from scripts import prepare_preferences as preferences

MANIFEST_FIELDS = frozenset({
    "format_version", "dataset", "records", "raw_filename", "raw_size_bytes", "raw_sha256",
    "compression", "compressed_size_bytes", "compressed_sha256", "part_size_bytes", "parts",
})
PART_FIELDS = frozenset({"file", "size_bytes", "sha256"})
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
PART_NAME = re.compile(r"dataset\.json\.gz\.part-[0-9]{2}\Z")


class ReconstructionError(ValueError):
    """Raised when the manifest, parts, or reconstructed bytes do not match."""


def object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    try:
        return preferences._object_without_duplicate_keys(pairs)
    except preferences.PreferenceDataError as error:
        raise ReconstructionError(str(error)) from error


def positive_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 1:
        raise ReconstructionError(f"manifest {name!r} must be a positive integer")
    return value


def digest_value(name: str, value: Any) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ReconstructionError(f"manifest {name!r} must be a lowercase SHA-256 digest")
    return value


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ReconstructionError(f"manifest must be a regular, non-symlink file: {path}")
    try:
        manifest = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=object_without_duplicate_keys,
        )
    except json.JSONDecodeError as error:
        raise ReconstructionError(
            f"invalid manifest JSON at line {error.lineno}, "
            f"column {error.colno}: {error.msg}"
        )
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_FIELDS:
        raise ReconstructionError("manifest has missing or unknown top-level fields")
    if manifest["format_version"] != 1:
        raise ReconstructionError("unsupported manifest format_version")
    if not isinstance(manifest["dataset"], str) or not manifest["dataset"]:
        raise ReconstructionError("manifest dataset must be a non-empty string")
    filename = manifest["raw_filename"]
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise ReconstructionError("manifest raw_filename must be a plain filename")
    if manifest["compression"] != "gzip --no-name --best":
        raise ReconstructionError("manifest compression is not the supported deterministic gzip mode")

    for name in ("records", "raw_size_bytes", "compressed_size_bytes", "part_size_bytes"):
        positive_int(name, manifest[name])
    digest_value("raw_sha256", manifest["raw_sha256"])
    digest_value("compressed_sha256", manifest["compressed_sha256"])

    parts = manifest["parts"]
    if not isinstance(parts, list) or not parts:
        raise ReconstructionError("manifest parts must be a non-empty list")
    seen: set[str] = set()
    for index, part in enumerate(parts):
        if not isinstance(part, dict) or set(part) != PART_FIELDS:
            raise ReconstructionError(f"manifest part {index} has missing or unknown fields")
        name = part["file"]
        if not isinstance(name, str) or not PART_NAME.fullmatch(name) or name in seen:
            raise ReconstructionError(f"manifest part {index} has an invalid or duplicate filename")
        seen.add(name)
        positive_int(f"parts[{index}].size_bytes", part["size_bytes"])
        if part["size_bytes"] > manifest["part_size_bytes"]:
            raise ReconstructionError(f"manifest part {index} exceeds part_size_bytes")
        digest_value(f"parts[{index}].sha256", part["sha256"])
    expected_entries = {path.name, *seen}
    actual_entries = {entry.name for entry in path.parent.iterdir()}
    if actual_entries != expected_entries:
        raise ReconstructionError(
            "dataset-parts directory differs from manifest; "
            f"missing={sorted(expected_entries - actual_entries)}, "
            f"unexpected={sorted(actual_entries - expected_entries)}"
        )
    return manifest


def write_and_hash(output: BinaryIO | None, digest: Any, value: bytes) -> int:
    digest.update(value)
    if output is not None:
        output.write(value)
    return len(value)


def _unpack(manifest_path: Path, manifest: dict[str, Any]) -> Iterator[bytes]:
    """Check all compressed bytes while decoding one gzip stream across parts."""
    compressed_digest = hashlib.sha256()
    decompressor = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    compressed_size = 0

    for index, part in enumerate(manifest["parts"]):
        part_path = manifest_path.parent / part["file"]
        if not part_path.is_file() or part_path.is_symlink():
            raise ReconstructionError(f"missing regular dataset part: {part_path}")
        part_digest = hashlib.sha256()
        part_size = 0
        with part_path.open("rb") as handle:
            while chunk := handle.read(256 * 1024):
                part_digest.update(chunk)
                compressed_digest.update(chunk)
                part_size += len(chunk)
                compressed_size += len(chunk)
                try:
                    yield decompressor.decompress(chunk)
                except zlib.error as error:
                    raise ReconstructionError(f"invalid gzip stream in part {index}: {error}")
        if part_size != part["size_bytes"]:
            raise ReconstructionError(f"part {index} size does not match manifest")
        if part_digest.hexdigest() != part["sha256"]:
            raise ReconstructionError(f"part {index} SHA-256 does not match manifest")

    try:
        yield decompressor.flush()
    except zlib.error as error:
        raise ReconstructionError(f"invalid gzip stream trailer: {error}")

    if not decompressor.eof or decompressor.unused_data:
        raise ReconstructionError("split archive is truncated or has trailing compressed data")
    if compressed_size != manifest["compressed_size_bytes"]:
        raise ReconstructionError("compressed size does not match manifest")
    if compressed_digest.hexdigest() != manifest["compressed_sha256"]:
        raise ReconstructionError("compressed SHA-256 does not match manifest")


def reconstruct(manifest_path: Path, manifest: dict[str, Any], output: BinaryIO | None) -> None:
    raw_digest = hashlib.sha256()
    raw_size = preferences.write_blocks(_unpack(manifest_path, manifest), partial(write_and_hash, output, raw_digest))
    if raw_size != manifest["raw_size_bytes"]:
        raise ReconstructionError("reconstructed size does not match manifest")
    if raw_digest.hexdigest() != manifest["raw_sha256"]:
        raise ReconstructionError("reconstructed SHA-256 does not match manifest")

    print(
        "Dataset parts verified: "
        f"parts={len(manifest['parts'])}, "
        f"compressed_bytes={manifest['compressed_size_bytes']}, "
        f"raw_bytes={raw_size}, "
        f"raw_sha256={raw_digest.hexdigest()}."
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--manifest", type=Path, default=Path("data/qwen36_offline_dataset/manifest.json"))
    action = result.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify-only", action="store_true")
    return result


def main() -> int:
    args = parser().parse_args()
    manifest_path = args.manifest
    manifest = load_manifest(manifest_path)
    if args.verify_only:
        reconstruct(manifest_path, manifest, None)
        return 0

    if args.output.exists() or args.output.is_symlink():
        raise ReconstructionError(f"refusing to overwrite existing output: {args.output}")
    with preferences.atomic_output(args.output) as handle:
        reconstruct(manifest_path, manifest, handle)
    print(f"Wrote verified dataset to {args.output}.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ReconstructionError, OSError) as error:
        raise SystemExit(f"error: {error}") from None
