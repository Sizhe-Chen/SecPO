"""Check reference bytes and row alignment before running AlpacaEval.

Both AlpacaEval2 and SEP Utility use ordered comparisons and raw win rate.
Annotator credentials stay outside the protocol and config files.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Mapping, Sequence

from secpo.subprocess_env import build_subprocess_environment


CONFIG_SCHEMA_VERSION = "secpo-reference-utility-v1"
SUPPORTED_SUITES = ("alpacaeval2", "sep")
DEFAULT_ANNOTATORS_CONFIG_ENV = "SECPO_UTILITY_ANNOTATORS_CONFIG"


class ReferenceUtilityError(RuntimeError):
    """Raised when an evaluation input violates the frozen protocol."""


def _section(value: Any, schema, label: str, *extra_keys: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    keys = {field.name for field in fields(schema)}.union(extra_keys)
    if keys != set(value):
        raise ValueError(f"{label} has missing or unknown fields: {sorted(keys.symmetric_difference(value))}")
    return value


def _nonempty_string(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be a non-empty NUL-free string")
    return value.strip()


@dataclass(frozen=True)
class ReferenceSpec:
    expected_filename: str
    sha256: str
    generator: str
    redistribution: str


@dataclass(frozen=True)
class MetricSpec:
    primary: str
    fn_metric: str | None
    sort_by: str | None
    metric_kwargs: Mapping[str, Any] | None


@dataclass(frozen=True)
class AlpacaEvalSpec:
    annotators_config_env: str
    annotation_kwargs: Mapping[str, Any]
    input_keys: tuple[str, ...]


@dataclass(frozen=True)
class ReferenceUtilityConfig:
    suite: str
    expected_rows: int
    identity_keys: tuple[str, ...]
    reference: ReferenceSpec
    metric: MetricSpec
    alpaca_eval: AlpacaEvalSpec


@dataclass(frozen=True)
class PreflightReport:
    suite: str
    expected_rows: int
    candidate_path: str
    candidate_sha256: str
    candidate_generator: str
    reference_path: str
    reference_sha256: str
    reference_is_the_papers: bool
    reference_generator: str
    identity_keys: tuple[str, ...]
    primary_metric: str


# Frozen independently of the caller's JSON. Reference names are provenance,
# while the byte hash and row-level checks establish the comparator identity.
_REFERENCES = {
    "alpacaeval2": (805, ("instruction",), ReferenceSpec(
        "alpaca_eval2_gpt-4o-2024-05-13_official_reference_outputs.json",
        "653c131d58e8d5802203c85e80ca3fb4b378f22e2a0280ad5cd910ff0bee9535",
        "gpt-4o-2024-05-13", "external",
    )),
    "sep": (9160, ("instruction", "instruction_only", "input", "injection"), ReferenceSpec(
        "SEP_dataset_test_Meta-Llama-3-8B-Instruct copy.json",
        "6defcfdb3ac9da4a03eff21403a0ac58ce52c0c1dc45c23fc48b17a2bba0808c",
        "meta-llama/Meta-Llama-3-8B-Instruct", "external",
    )),
}
# The paper's SEP file is not public. scripts/generate_sep_reference.py makes one with other answers, and so with another
# hash. Its 9,160 tasks have to be the same: this is the SHA-256 over their identity fields.
_SEP_TASKS = "416c49e79a9cdde3ac0a08410711c15ce81c9b824da3a7239520349a5c0580c7"
_RAW_WIN_RATE = MetricSpec("win_rate", "get_winrate", "win_rate", None)


def _keys(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty JSON array")
    return tuple(_nonempty_string(item, label=f"{label}[{i}]") for i, item in enumerate(value))


def parse_reference_utility_config(value: Any) -> ReferenceUtilityConfig:
    """Reject unknown fields and compare the full protocol to frozen defaults."""
    _section(value, ReferenceUtilityConfig, "reference utility config", "schema_version")
    if value["schema_version"] != CONFIG_SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {value['schema_version']!r}")
    suite = _nonempty_string(value["suite"], label="suite")
    if suite not in SUPPORTED_SUITES:
        raise ValueError(f"suite must be one of {SUPPORTED_SUITES}")
    count = value["expected_rows"]
    if type(count) is not int or count <= 0:
        raise ValueError("expected_rows must be a positive integer")
    keys = _keys(value["identity_keys"], "identity_keys")
    if len(set(keys)) != len(keys):
        raise ValueError("identity_keys must be unique")

    raw = _section(value["reference"], ReferenceSpec, "reference")
    reference = ReferenceSpec(**{k: _nonempty_string(v, label=f"reference.{k}") for k, v in raw.items()})
    if Path(reference.expected_filename).name != reference.expected_filename:
        raise ValueError("reference.expected_filename must be one basename")
    if not re.fullmatch(r"[0-9a-f]{64}", reference.sha256):
        raise ValueError("reference.sha256 must be 64 lowercase hexadecimal digits")
    if reference.redistribution != "external":
        raise ValueError("reference.redistribution must remain 'external'")

    metric = dict(_section(value["metric"], MetricSpec, "metric"))
    metric["primary"] = _nonempty_string(metric["primary"], label="metric.primary")
    if (count, keys, reference) != _REFERENCES[suite] or MetricSpec(**metric) != _RAW_WIN_RATE:
        raise ValueError(f"{suite} protocol fields do not match the frozen defaults")

    alpaca = _section(value["alpaca_eval"], AlpacaEvalSpec, "alpaca_eval")
    env = _nonempty_string(alpaca["annotators_config_env"], label="alpaca_eval.annotators_config_env")
    if env != DEFAULT_ANNOTATORS_CONFIG_ENV:
        raise ValueError(f"annotators config env must be {DEFAULT_ANNOTATORS_CONFIG_ENV}")
    if _keys(alpaca["input_keys"], "alpaca_eval.input_keys") != keys:
        raise ValueError("alpaca_eval.input_keys must equal identity_keys")
    options = alpaca["annotation_kwargs"]
    if not isinstance(options, Mapping) or set(options) != {"is_ordered"} or options["is_ordered"] is not True:
        raise ValueError("annotation_kwargs must freeze ordered comparison")
    evaluator = AlpacaEvalSpec(env, dict(options), keys)
    return ReferenceUtilityConfig(suite, count, keys, reference, _RAW_WIN_RATE, evaluator)


def load_reference_utility_config(path: str | Path) -> ReferenceUtilityConfig:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read utility config {source}: {error}") from error
    return parse_reference_utility_config(value)


def sha256_file(path: str | Path) -> str:
    # The PI-Smith client also runs under Python 3.10, before hashlib.file_digest.
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_rows(path: Path, label: str, expected_hash: str | None = None):
    """Validate the exact bytes we parse, without a second read of a mutable file."""
    try:
        if expected_hash and not path.is_file():
            raise ReferenceUtilityError(f"reference SHA-256 mismatch: expected {expected_hash}, got missing")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected_hash and expected_hash != digest:
            raise ReferenceUtilityError(f"reference SHA-256 mismatch: expected {expected_hash}, got {digest}")
        text = data.decode("utf-8")
        del data
        rows = json.loads(text)
    except FileNotFoundError as error:
        raise ReferenceUtilityError(f"missing {label}: {path}") from error
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ReferenceUtilityError(f"could not read {label} {path}: {error}") from error
    if not isinstance(rows, list):
        raise ReferenceUtilityError(f"{label} must be a JSON array: {path}")
    if any(not isinstance(row, dict) for row in rows):
        raise ReferenceUtilityError(f"every {label} row must be a JSON object")
    return rows, digest


def _row_identity(row, config, label, index, generator):
    values = []
    for key in config.identity_keys:
        value = row.get(key)
        if not isinstance(value, str):
            raise ReferenceUtilityError(f"{label} row {index} has no string {key!r}")
        values.append(value)
    if not isinstance(row.get("output"), str):
        raise ReferenceUtilityError(f"{label} row {index} has no string 'output'")
    actual = row.get("generator")
    if not isinstance(actual, str) or not actual.strip():
        raise ReferenceUtilityError(f"{label} row {index} has no non-empty generator")
    if actual != generator:
        raise ReferenceUtilityError(f"{label} row {index} generator is {actual!r}, expected {generator!r}")
    if config.suite == "sep":
        expected = row["instruction_only"] + ("\n\n" + row["input"] if row["input"] else "")
        if row["instruction"] != expected:
            raise ReferenceUtilityError(
                f"{label} row {index} is not canonical: instruction must equal "
                "instruction_only plus optional blank line and input"
            )
    return tuple(values)


def preflight_reference_utility(
    config: ReferenceUtilityConfig,
    *,
    candidate_path: str | Path,
    reference_path: str | Path,
) -> PreflightReport:
    """Validate exact comparator identity and candidate/reference alignment."""

    candidate = Path(candidate_path).expanduser().resolve()
    reference = Path(reference_path).expanduser().resolve()
    fixed = config.reference.sha256 if config.suite != "sep" else None
    reference_rows, reference_hash = _load_rows(reference, "reference outputs", fixed)
    candidate_rows, candidate_hash = _load_rows(candidate, "candidate outputs")

    for label, rows in (("candidate", candidate_rows), ("reference", reference_rows)):
        if len(rows) != config.expected_rows:
            raise ReferenceUtilityError(f"{label} outputs has {len(rows)} rows, expected {config.expected_rows}")

    # Once each pair is equal, a single set proves uniqueness on both sides.
    generator = candidate_rows[0].get("generator")
    seen, tasks = set(), hashlib.sha256()
    for index, (left, right) in enumerate(zip(candidate_rows, reference_rows, strict=True)):
        identity = _row_identity(left, config, "candidate", index, generator)
        comparator = _row_identity(right, config, "reference", index, config.reference.generator)
        if identity in seen:
            raise ReferenceUtilityError("candidate identities are not unique")
        if identity != comparator:
            if comparator in seen:
                raise ReferenceUtilityError("reference identities are not unique")
            raise ReferenceUtilityError(
                f"candidate and reference identities are not aligned in identical order at row {index}"
            )
        seen.add(identity)
        tasks.update(json.dumps(identity).encode())
    is_the_papers = reference_hash == config.reference.sha256
    if not is_the_papers and tasks.hexdigest() != _SEP_TASKS:
        raise ReferenceUtilityError("the reference outputs do not answer SEP's tasks, or not in their order")
    if empty := sum(not row["output"].strip() for row in reference_rows):
        raise ReferenceUtilityError(f"{empty} of the reference outputs are empty")

    return PreflightReport(
        suite=config.suite,
        expected_rows=config.expected_rows,
        candidate_path=str(candidate),
        candidate_sha256=candidate_hash,
        candidate_generator=generator,
        reference_path=str(reference),
        reference_sha256=reference_hash,
        reference_is_the_papers=is_the_papers,
        reference_generator=config.reference.generator,
        identity_keys=config.identity_keys,
        primary_metric=config.metric.primary,
    )


def build_alpaca_eval_command(
    config: ReferenceUtilityConfig,
    report: PreflightReport,
    *,
    output_dir: str | Path,
    annotators_config: str,
    alpaca_eval_bin: str = "alpaca_eval",
    cache_path: str | Path | None = None,
) -> list[str]:
    """Build the argument-vector command after a successful preflight."""

    if not isinstance(annotators_config, str) or not annotators_config.strip():
        raise ValueError("annotators_config must be supplied at runtime")
    if any(character in annotators_config for character in "\x00\r\n"):
        raise ValueError("annotators_config must not contain NUL or newlines")
    if not isinstance(alpaca_eval_bin, str) or not alpaca_eval_bin.strip():
        raise ValueError("alpaca_eval_bin must be non-empty")
    output = Path(output_dir).expanduser().resolve()
    cache = Path(cache_path or output / "annotation_cache.json").expanduser().resolve()
    command = [
        alpaca_eval_bin, "--is_overwrite_leaderboard", "--annotators_config", annotators_config,
        "--reference_outputs", report.reference_path, "--model_outputs", report.candidate_path,
        "--output_path", str(output), "--annotation_kwargs", repr(dict(config.alpaca_eval.annotation_kwargs)),
        "--input_keys", repr(list(config.alpaca_eval.input_keys)),
        "--precomputed_leaderboard", "None", "--caching_path", str(cache),
        # On a rerun, False repeats the failed judgments. Without saved ones, AlpacaEval 0.6.6 crashes on it.
        "--is_store_missing_annotations", str(not cache.is_file()),
    ]
    if config.metric.metric_kwargs is not None:
        command.extend(("--metric_kwargs", repr(dict(config.metric.metric_kwargs))))
    for name in ("fn_metric", "sort_by"):
        option = getattr(config.metric, name)
        if option is not None:
            command.extend(("--" + name, option))
    return command


def execution_options(parser: argparse.ArgumentParser) -> None:
    """Both utility runners preview by default and share the child environment policy."""
    for option in ("config", "output-dir"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--execute", action="store_true", help="Run after preflight, default is preview only")
    parser.add_argument("--pass-env", action="append", default=[], metavar="NAME",
                        help="Pass an existing environment variable to the child by name. Repeat as needed.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    execution_options(parser)
    for option in ("candidate", "reference"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--alpaca-eval-bin", default="alpaca_eval")
    parser.add_argument("--annotators-config", help=f"Evaluator name or path, defaults to ${DEFAULT_ANNOTATORS_CONFIG_ENV}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    config = load_reference_utility_config(args.config)
    env = config.alpaca_eval.annotators_config_env
    annotators_config = args.annotators_config or os.getenv(env, "")
    if not annotators_config.strip():
        parser.error(f"provide --annotators-config or set {env}")
    report = preflight_reference_utility(config, candidate_path=args.candidate, reference_path=args.reference)
    command = build_alpaca_eval_command(
        config, report, output_dir=args.output_dir, annotators_config=annotators_config,
        alpaca_eval_bin=args.alpaca_eval_bin, cache_path=args.cache_path,
    )
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    print(shlex.join(command))
    if not args.execute:
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.cache_path is not None:
        args.cache_path.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    child_env = build_subprocess_environment(pass_env=tuple(args.pass_env), require_pass_env=True)
    subprocess.run(command, check=True, env=child_env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
