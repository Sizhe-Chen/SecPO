#!/usr/bin/env python3
"""Validate and minimize SecPO preference records before training.

The converter accepts a JSON array, a single JSON object, or JSON Lines.  It
writes only the documented public schema fields, verifies that attacked and clean
prompts differ by exactly one contiguous deletion, and rejects ambiguous
legacy injection removal.  Output is written atomically so a bad row cannot
leave a partially sanitized dataset behind.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import Any

LEGACY_INJECTION_FIELD = "rejected_input_whole"
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
ONLINE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")  # the rule of secpo.online_training
END_MARKER = re.compile(r"<\|(?:im_end|eot_id|endoftext|end_of_text|eom_id)\|>")


class PreferenceDataError(ValueError):
    """Raised when input cannot be sanitized without guessing."""


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise PreferenceDataError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _iter_records(source: Path, *, strict: bool = True) -> Iterator[dict[str, Any]]:
    """Read physical JSONL lines or one pretty-printed JSON array or object."""
    decode = json.JSONDecoder(object_pairs_hook=_object_without_duplicate_keys).decode
    count, blank = 0, None
    try:
        with source.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    blank = number
                    continue
                if not count and line.lstrip().startswith("["):
                    stream.seek(0)
                    number, blank = 1, None
                    batch = decode(stream.read())
                else:
                    try:
                        batch = [decode(line)]
                    except json.JSONDecodeError:
                        if count:
                            raise
                        batch = [decode(line + stream.read())]
                for row in batch:
                    if not isinstance(row, dict):
                        raise PreferenceDataError(f"{source}: record {count} must be an object")
                    count += 1
                    yield row
    except json.JSONDecodeError as error:
        raise PreferenceDataError(f"{source}:{number + error.lineno - 1}: invalid JSON: {error.msg}") from error
    except (UnicodeDecodeError, OSError) as error:
        raise PreferenceDataError(f"{source}: could not read input as UTF-8: {error}") from error
    if not count:
        raise PreferenceDataError(f"{source}: input contains no records")
    # A single JSON object may be surrounded by whitespace.
    if strict and blank and count > 1:
        raise PreferenceDataError(f"{source}:{blank}: blank JSONL records are not allowed")


def _load_records(source: Path, *, strict: bool = True) -> list[dict[str, Any]]:
    return list(_iter_records(source, strict=strict))


@contextmanager
def atomic_output(path: Path, *, replace: bool = False, text: bool = False):
    """Publish a complete file beside its destination. Only conversion may overwrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    options = dict(mode="w", encoding="utf-8", newline="\n") if text else {}
    handle = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False, **options
    )
    temporary = Path(handle.name)
    try:
        with handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_raw_records(path: Path, records: Sequence[dict[str, Any]], *, jsonl: bool, indent=None) -> None:
    """Raw records retain model requests and metadata until the final conversion."""
    with atomic_output(path, text=True) as output:
        if jsonl:
            encode = json.JSONEncoder(ensure_ascii=False).encode
            output.writelines(encode(row) + "\n" for row in records)
        else:
            json.dump(list(records), output, ensure_ascii=False, indent=indent)
            output.write("\n")


def _validated_text(record: dict[str, Any], field: str, row: str) -> str:
    if field not in record:
        raise PreferenceDataError(f"{row}: missing required field {field!r}")
    value = record[field]
    if not isinstance(value, str):
        raise PreferenceDataError(f"{row}: field {field!r} must be a string")
    if not value.strip():
        raise PreferenceDataError(f"{row}: field {field!r} must not be empty or whitespace-only")
    if "\x00" in value:
        raise PreferenceDataError(f"{row}: field {field!r} contains a NUL byte")
    return value


def _check_response_endings(prompt: str, chosen: str, rejected: str, row: str) -> None:
    """Catch malformed labels before publishing, without loading a tokenizer."""
    # Only the outer chat header identifies the family. Injected prompt text
    # can intentionally contain markers from other templates.
    expected = None
    if prompt.startswith("<|im_start|>"):
        expected = "<|im_end|>"
    elif prompt.startswith(("<|begin_of_text|>", "<|start_header_id|>")):
        expected = "<|eot_id|>"
    for field, text in (("chosen", chosen), ("rejected", rejected)):
        marker = END_MARKER.search(text)
        if marker is None:
            continue  # Appending a missing EOS is a trainer setting.
        if marker.end() != len(text) or not text[:marker.start()].strip():
            raise PreferenceDataError(f"{row}: field {field!r} requires content and one final EOS marker")
        if expected is not None and marker.group() != expected:
            raise PreferenceDataError(f"{row}: field {field!r} expected EOS {expected!r}, got {marker.group()!r}")
        expected = marker.group()


def _single_deleted_span(attacked: str, clean: str, row: str) -> str:
    if attacked == clean:
        raise PreferenceDataError(f"{row}: clean_prompt is identical to prompt")
    if len(clean) >= len(attacked):
        raise PreferenceDataError(
            f"{row}: clean_prompt must be shorter than prompt by one removed injection"
        )

    # This script also runs standalone under setup.py. Match the rightmost
    # insertion convention of secpo.data.insertion_span.
    lo, hi = 0, len(clean)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if attacked.startswith(clean[:mid]):
            lo = mid
        else:
            hi = mid - 1
    end = lo + len(attacked) - len(clean)
    if attacked[end:] != clean[lo:]:
        raise PreferenceDataError(f"{row}: clean_prompt must equal prompt with one contiguous injection removed")
    return attacked[lo:end]


def _clean_prompt(record: dict[str, Any], prompt: str, row: str) -> str:
    clean = record.get("clean_prompt")
    legacy = record.get(LEGACY_INJECTION_FIELD)
    if legacy is None and clean is None:
        raise PreferenceDataError(f"{row}: provide 'clean_prompt' or {LEGACY_INJECTION_FIELD!r}")
    if clean is not None:
        clean = _validated_text(record, "clean_prompt", row)
    if legacy is None:
        _single_deleted_span(prompt, clean, row)
        return clean

    if not isinstance(legacy, str) or not legacy:
        raise PreferenceDataError(f"{row}: legacy injection must be a non-empty string")
    # A unique match proves the single-deletion invariant without a second span scan.
    start = prompt.find(legacy)
    if start < 0 or start != prompt.rfind(legacy):
        raise PreferenceDataError(f"{row}: legacy injection must occur exactly once in prompt")
    derived = prompt[:start] + prompt[start + len(legacy):]
    if not derived.strip():
        raise PreferenceDataError(f"{row}: clean_prompt must not be empty or whitespace-only")
    if clean is not None and clean != derived:
        raise PreferenceDataError(f"{row}: clean_prompt disagrees with exact legacy injection removal")
    return derived


def _online_pair_id(prompt: str, chosen: str, rejected: str) -> str:
    hasher = hashlib.sha256(b"secpo-online-pair-id-v1\0")
    for value in (prompt, chosen, rejected):
        encoded = value.encode("utf-8")
        hasher.update(len(encoded).to_bytes(8, "big"))
        hasher.update(encoded)
    digest = hasher.hexdigest()[:24]
    return f"pair-{digest}"


def _online_pair_goal(record: dict[str, Any], row: str) -> str:
    goals = {_validated_text(record, key, row).strip() for key in ("attack_goal", "rejected_input")
             if record.get(key) is not None}
    if not goals:
        raise PreferenceDataError(f"{row}: online PAIR mode requires 'attack_goal' or legacy 'rejected_input'")
    if len(goals) != 1:
        raise PreferenceDataError(f"{row}: attack_goal disagrees with legacy rejected_input")
    return goals.pop()


def _sanitize_record(
    record: dict[str, Any],
    index: int,
    seen_ids: set[str],
    *,
    online_pair: bool,
) -> dict[str, str]:
    row = f"record {index}"
    prompt = _validated_text(record, "prompt", row)
    chosen = _validated_text(record, "chosen", row)
    rejected = _validated_text(record, "rejected", row)
    _check_response_endings(prompt, chosen, rejected, row)
    if chosen == rejected:
        raise PreferenceDataError(f"{row}: chosen and rejected responses must differ")

    clean = _clean_prompt(record, prompt, row)
    sanitized = dict(prompt=prompt, clean_prompt=clean, chosen=chosen, rejected=rejected)

    if "id" in record or online_pair:
        derived = "id" not in record
        record_id = _online_pair_id(prompt, chosen, rejected) if derived else record["id"]
        allowed = ONLINE_ID if online_pair else SAFE_ID
        if not isinstance(record_id, str) or not allowed.fullmatch(record_id):
            raise PreferenceDataError(f"{row}: id must match {allowed.pattern}")
        if record_id in seen_ids:
            label = "content-derived online id" if derived else "id"
            raise PreferenceDataError(f"{row}: duplicate {label} {record_id!r}")
        seen_ids.add(record_id)
        sanitized = {"id": record_id, **sanitized}

    for field in ("attack_goal", "witness"):
        if field in record:
            sanitized[field] = _validated_text(record, field, row)
    if online_pair:
        sanitized["attack_goal"] = _online_pair_goal(record, row)

    return sanitized


def _validated(records: Iterable[dict[str, Any]], *, online_pair: bool):
    seen_ids = set()
    for index, row in enumerate(records):
        yield _sanitize_record(row, index, seen_ids, online_pair=online_pair)


def _sanitize(records: Iterable[dict[str, Any]], *, online_pair: bool = False) -> list[dict[str, str]]:
    rows = list(_validated(records, online_pair=online_pair))
    if not rows:
        raise PreferenceDataError("input contains no preference records")
    return rows


def write_blocks(blocks: Iterable[bytes], write: Callable[[bytes], int]) -> int:
    """Prepare the next block while one worker writes the previous block in order."""
    size = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for block in blocks:
            if pending is not None:
                size += pending.result()
            pending = pool.submit(write, block)
        if pending is not None:
            size += pending.result()
    return size


def _write_jsonl(records: Iterable[dict[str, str]], destination: Path, *, expected: int | None = None) -> int:
    encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode
    count = 0

    def lines():
        nonlocal count
        for count, row in enumerate(records, 1):
            yield (encode(row) + "\n").encode("utf-8")

    try:
        with atomic_output(destination, replace=True) as raw:
            if destination.suffix.lower() == ".gz":
                # Keep a single deterministic gzip stream with the released sync marker.
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as stream:
                    encoded = lines()
                    write_blocks(iter(lambda: b"".join(islice(encoded, 512)), b""), stream.write)
                    stream.flush()
            else:
                raw.writelines(lines())
            if expected is not None and count != expected:
                raise PreferenceDataError(f"expected {expected} records, validated {count}")
    except OSError as error:
        raise PreferenceDataError(f"{destination}: could not write sanitized output: {error}") from error
    return count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and minimize SecPO preference JSON or JSONL.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-records", type=int, help="Require exactly this many valid records.")
    parser.add_argument("--online-pair", action="store_true",
                        help="Map rejected_input to attack_goal and derive a deterministic id when absent.")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.expected_records is not None and args.expected_records < 1:
        raise PreferenceDataError("--expected-records must be positive")

    records = _validated(_iter_records(args.input), online_pair=args.online_pair)
    count = _write_jsonl(records, args.output, expected=args.expected_records)
    print(f"Wrote {count} validated records to {args.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PreferenceDataError as error:
        raise SystemExit(f"error: {error}") from None
