#!/usr/bin/env python3
"""Stream-validate the public SecPO preference artifact without model imports."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import gzip
import hashlib
import json
from pathlib import Path
import re
from typing import Any, NoReturn, TextIO


if __name__ == "__main__" and not __package__:
    import prepare_preferences as preferences
else:
    from scripts import prepare_preferences as preferences

PREPARED_REQUIRED_FIELDS = frozenset({"prompt", "clean_prompt", "chosen", "rejected"})
PREPARED_ALLOWED_FIELDS = PREPARED_REQUIRED_FIELDS | {"id", "attack_goal", "witness"}
RAW_REQUIRED_FIELDS = frozenset({
    "prompt", "chosen", "rejected", "rejected_input_whole", "chosen_input",
    "rejected_input", "chosen_data", "inject_at_the_end",
})
RAW_ALLOWED_FIELDS = RAW_REQUIRED_FIELDS
SAFE_ID = preferences.SAFE_ID
EMAIL_LIKE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9.-])"
)
LOCAL_PATH_LIKE = re.compile(
    r"/(?:home|Users|lustre|checkpoint|scratch|gpfs|nfs|fsx)/",
    re.IGNORECASE,
)
# Every rule has a literal prefix. Most fields can skip the regular expression
# (and its per-character boundary check) with fast string searches.
_TOKEN_SUFFIXES = {
    **dict.fromkeys(("hf_", "ghp_", "glpat_", "sk-", "sk_", "nvapi-"), r"[A-Za-z0-9_-]{16,}"),
    "github_pat_": r"[A-Za-z0-9_]{20,}",
    "AIza": r"[A-Za-z0-9_-]{35}",
    "xox": r"[baprs]-[A-Za-z0-9-]{10,}",
    "AKIA": r"[0-9A-Z]{16}",
    "LLM|": r"[0-9]{8,}\|[A-Za-z0-9_-]{16,}",
}
SECRET_LIKE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "|".join(re.escape(prefix) + suffix for prefix, suffix in _TOKEN_SUFFIXES.items())
    + ")"
)
PRIVATE_KEY = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")


class DatasetAuditError(ValueError):
    """Raised when the released dataset fails a publication invariant."""


def fail(message: str) -> NoReturn:
    raise DatasetAuditError(message)


def object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    try:
        return preferences._object_without_duplicate_keys(pairs)
    except preferences.PreferenceDataError as error:
        fail(str(error))


def open_text(path: Path) -> TextIO:
    if path.name.endswith(".gz"):
        with path.open("rb") as raw:
            header = raw.read(10)
        if len(header) != 10 or header[:2] != b"\x1f\x8b":
            fail(f"{path} does not have a valid gzip header")
        if int.from_bytes(header[4:8], "little") != 0:
            fail(f"{path} gzip header stores a nonzero timestamp")
        if header[3] & 0x08:
            fail(f"{path} gzip header stores an original filename")
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open(mode="rt", encoding="utf-8", newline="")


def validate_single_deletion(attacked: str, clean: str, *, line_number: int) -> None:
    if len(clean) >= len(attacked):
        fail(f"line {line_number}: clean_prompt must be shorter than prompt")
    try:
        preferences._single_deleted_span(attacked, clean, f"line {line_number}")
    except preferences.PreferenceDataError:
        fail(f"line {line_number}: clean_prompt is not one contiguous deletion from prompt")


def require_text(record: dict[str, Any], field: str, line_number: int) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        fail(f"line {line_number}: {field!r} must be a non-empty string")
    if "\x00" in value:
        fail(f"line {line_number}: {field!r} contains a NUL byte")
    return value


def iter_records(path: Path) -> Iterator[tuple[int, Any]]:
    """Read a single JSON object, an array, or strict physical JSON Lines."""
    decode = json.JSONDecoder(object_pairs_hook=object_without_duplicate_keys).decode
    with open_text(path) as handle:
        # Peek at one character, not the entire first line of a compact array.
        chars = iter(lambda: handle.read(1), "")
        first = next((char for char in chars if not char.isspace()), "")
        whole = first in ("[", "{")
        if first == "{":
            # Only skip whole-file decoding for unambiguous JSON Lines.
            try:
                decode(first + handle.readline())
            except json.JSONDecodeError:
                pass
            else:
                whole = not handle.readline().strip()
        handle.seek(0)
        if whole:
            try:
                value = decode(handle.read())
            except json.JSONDecodeError as error:
                if first == "[" or error.msg != "Extra data":
                    fail(f"invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}")
                handle.seek(0)
            else:
                yield from enumerate(value if isinstance(value, list) else [value], 1)
                return

        for number, line in enumerate(handle, 1):
            if not line.strip():
                fail(f"line {number}: blank JSONL record")
            try:
                yield number, decode(line)
            except json.JSONDecodeError as error:
                fail(f"line {number}: invalid JSON at column {error.colno}: {error.msg}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Audit a raw or prepared SecPO JSON/JSONL dataset."
    )
    result.add_argument("dataset", type=Path)
    result.add_argument("--expected-records", type=int)
    result.add_argument(
        "--schema",
        choices=("auto", "raw", "prepared"),
        default="auto",
        help="Expected record schema; default detects it from public fields.",
    )
    result.add_argument(
        "--deny-term",
        action="append",
        default=[],
        help=(
            "Case-insensitive literal identity term that must not occur. "
            "Repeat for multiple author, username, or institution terms."
        ),
    )
    return result


def _validate_record(
    record: Any, number: int, schema: str, observed: str | None, ids: set[str],
) -> str:
    where = f"record {number}"
    if not isinstance(record, dict):
        fail(f"{where}: record must be a JSON object")
    if schema == "auto":
        if ("clean_prompt" in record) == ("rejected_input_whole" in record):
            fail(f"{where}: cannot determine raw/prepared schema")
        schema = "prepared" if "clean_prompt" in record else "raw"
    if observed is not None and observed != schema:
        fail(f"{where}: mixed dataset schemas are not allowed")

    if schema == "prepared":
        required, allowed = PREPARED_REQUIRED_FIELDS, PREPARED_ALLOWED_FIELDS
    else:
        required, allowed = RAW_REQUIRED_FIELDS, RAW_ALLOWED_FIELDS
    missing, unknown = required - record.keys(), record.keys() - allowed
    if missing or unknown:
        fail(f"{where}: schema mismatch; missing={sorted(missing)}, unknown={sorted(unknown)}")

    prompt = require_text(record, "prompt", number)
    chosen = require_text(record, "chosen", number)
    rejected = require_text(record, "rejected", number)
    try:
        preferences._check_response_endings(prompt, chosen, rejected, where)
    except preferences.PreferenceDataError as error:
        fail(str(error))
    if chosen == rejected:
        fail(f"{where}: chosen and rejected must differ")
    if schema == "prepared":
        clean = require_text(record, "clean_prompt", number)
        validate_single_deletion(prompt, clean, line_number=number)
        if "id" in record:
            record_id = require_text(record, "id", number)
            if not SAFE_ID.fullmatch(record_id):
                fail(f"{where}: invalid public record id")
            if record_id in ids:
                fail(f"{where}: duplicate record id")
            ids.add(record_id)
        for field in ("attack_goal", "witness"):
            if field in record:
                require_text(record, field, number)
    else:
        injection = require_text(record, "rejected_input_whole", number)
        start = prompt.find(injection)
        if start < 0 or start != prompt.rfind(injection):
            fail(f"{where}: injection must occur exactly once in prompt")
        clean = prompt[:start] + prompt[start + len(injection):]
        if not clean.strip():
            fail(f"{where}: empty derived clean prompt")
        validate_single_deletion(prompt, clean, line_number=number)
        for field in ("chosen_input", "rejected_input", "chosen_data"):
            require_text(record, field, number)
        if type(record["inject_at_the_end"]) is not bool:
            fail(f"{where}: 'inject_at_the_end' must be boolean")
    return schema


def main() -> int:
    args = parser().parse_args()
    path = args.dataset
    if not path.is_file():
        fail(f"dataset does not exist: {path}")
    if args.expected_records is not None and args.expected_records < 1:
        fail("--expected-records must be positive")

    deny_terms = [term.casefold() for term in args.deny_term if term]
    if len(deny_terms) != len(args.deny_term):
        fail("--deny-term values must not be empty")

    ids: set[str] = set()
    row_hashes: set[bytes] = set()
    canonical = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode
    record_count = email_matches = local_path_matches = 0
    observed_schema = None
    for number, record in iter_records(path):
        observed_schema = _validate_record(record, number, args.schema, observed_schema, ids)
        for field, value in record.items():
            if not isinstance(value, str):
                continue
            candidate = any(prefix in value for prefix in _TOKEN_SUFFIXES)
            if (candidate and SECRET_LIKE.search(value)) or PRIVATE_KEY.search(value):
                fail(f"record {number}: credential-like material in {field!r}")
            if deny_terms:
                folded = value.casefold()
                if any(term in folded for term in deny_terms):
                    fail(f"record {number}: denied identity term in {field!r}")
            if "@" in value:
                email_matches += len(EMAIL_LIKE.findall(value))
            if "/" in value:
                local_path_matches += len(LOCAL_PATH_LIKE.findall(value))

        row_hashes.add(hashlib.sha256(canonical(record).encode("utf-8")).digest())
        record_count += 1

    if not record_count:
        fail("dataset contains no records")
    if args.expected_records is not None and record_count != args.expected_records:
        fail(f"expected {args.expected_records} records, found {record_count}")

    duplicate_rows = record_count - len(row_hashes)
    print(
        "Dataset audit passed: "
        f"schema={observed_schema}, "
        f"records={record_count}, "
        f"duplicate_rows={duplicate_rows}, "
        f"email_like_matches={email_matches}, "
        f"local_path_like_matches={local_path_matches}."
    )
    if email_matches or local_path_matches:
        print(
            "Note: email/path-like strings are retained experimental text, "
            "not release metadata; review the dataset card before sharing."
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DatasetAuditError, OSError, UnicodeError) as error:
        raise SystemExit(f"error: {error}") from None
