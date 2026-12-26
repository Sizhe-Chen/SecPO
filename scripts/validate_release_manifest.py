#!/usr/bin/env python3
"""Validate the release tree against its deny-first manifest.

This tool only reads files. It never copies, deletes, archives, or modifies the
release tree. Deny rules take precedence over every profile allow rule.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable


CLASSIFICATIONS = {"include", "refactor", "external", "exclude", "missing"}
ALLOW_MODES = {"glob", "exact"}
TEXT_READ_LIMIT = 4_000_000


class ManifestError(ValueError):
    """Raised when the manifest itself is malformed."""


def _matches(path: str, patterns: Iterable[str]) -> bool:
    return any(
        fnmatch.fnmatchcase(path, pattern)
        or (
            pattern.startswith("**/")
            and fnmatch.fnmatchcase(path, pattern.removeprefix("**/"))
        )
        for pattern in patterns
    )


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ManifestError(f"cannot read JSON manifest: {error}") from error
    if not isinstance(value, dict):
        raise ManifestError("manifest root must be an object")
    return value


def _text(item: Any) -> bool:
    return isinstance(item, str) and bool(item)


def _path_list(items: Any) -> bool:
    return isinstance(items, list) and all(map(_text, items))


def _wildcard(path: str) -> bool:
    return any(character in path for character in "*?[")


def _validate_policy(policy: Any) -> list[str]:
    if not isinstance(policy, dict):
        return ["policy must be an object"]
    if policy.get("default_action") != "deny":
        return ["policy.default_action must be 'deny'"]

    errors = []
    paths = policy.get("loopback_endpoint_exceptions", [])
    if not _path_list(paths):
        errors.append("policy.loopback_endpoint_exceptions must be a list of strings")
    elif any(map(_wildcard, paths)):
        errors.append("policy.loopback_endpoint_exceptions must contain exact paths only")

    exceptions = policy.get("content_match_exceptions", [])
    if not isinstance(exceptions, list):
        return errors + ["policy.content_match_exceptions must be a list"]
    fields = ("path", "rule", "match_sha256", "reason")
    rules = {label for label, _ in _content_rules()}
    seen = set()
    for index, item in enumerate(exceptions):
        where = f"policy.content_match_exceptions[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{where} must be an object")
            continue
        if item.keys() != set(fields):
            errors.append(f"{where} must have exactly {sorted(fields)}")
            continue
        path, rule, digest, reason = (item[key] for key in fields)
        if not _text(path):
            errors.append(f"{where}.path must be a non-empty string")
        elif _wildcard(path):
            errors.append(f"{where}.path must be exact")
        if not _text(rule) or rule not in rules:
            errors.append(f"{where}.rule must name a content rule")
        if not _text(digest) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            errors.append(f"{where}.match_sha256 must be lowercase SHA-256")
        if not _text(reason) or not reason.strip():
            errors.append(f"{where}.reason must be a non-empty string")
        identity = (path, rule, digest)
        if all(isinstance(value, str) for value in identity):
            if identity in seen:
                errors.append(f"duplicate content-match exception: {identity}")
            seen.add(identity)
    return errors


def validate_manifest_schema(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if manifest.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    errors.extend(_validate_policy(manifest.get("policy")))

    profiles = manifest.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        errors.append("profiles must be a non-empty object")
        profiles = {}
    active_profile = manifest.get("active_profile")
    if not isinstance(active_profile, str) or active_profile not in profiles:
        errors.append("active_profile must name a declared profile")

    for name, profile in profiles.items():
        if not _text(name):
            errors.append("profile names must be non-empty strings")
            continue
        if not isinstance(profile, dict):
            errors.append(f"profile {name!r} must be an object")
            continue
        allowed = profile.get("allow_globs", [])
        for key in ("allow_globs", "required_paths"):
            if not _path_list(profile.get(key, [])):
                errors.append(f"profile {name!r} {key} must be a list of strings")
        mode = profile.get("allow_mode", "glob")
        if not _text(mode) or mode not in ALLOW_MODES:
            errors.append(f"profile {name!r} allow_mode must be one of {sorted(ALLOW_MODES)}")
        elif mode == "exact" and isinstance(allowed, Iterable):
            for path in allowed:
                if _text(path) and _wildcard(path):
                    errors.append(f"profile {name!r} exact allowlist contains wildcard: {path}")
        parent = profile.get("extends")
        if parent is not None and (not isinstance(parent, str) or parent not in profiles):
            errors.append(f"profile {name!r} extends unknown profile {parent!r}")

    components = manifest.get("components")
    if not isinstance(components, list) or not components:
        errors.append("components must be a non-empty list")
        components = []
    seen_ids: set[str] = set()
    for index, component in enumerate(components):
        where = f"components[{index}]"
        if not isinstance(component, dict):
            errors.append(f"{where} must be an object")
            continue
        component_id = component.get("id")
        if not _text(component_id):
            errors.append(f"{where}.id must be a non-empty string")
        elif component_id in seen_ids:
            errors.append(f"duplicate component id: {component_id}")
        else:
            seen_ids.add(component_id)
        classification = component.get("classification")
        if not _text(classification) or classification not in CLASSIFICATIONS:
            errors.append(f"{where}.classification must be one of {sorted(CLASSIFICATIONS)}")
        if not _text(component.get("scope")):
            errors.append(f"{where}.scope must be a non-empty string")
    return errors


def resolve_profile(
    manifest: dict[str, Any], profile_name: str
) -> tuple[list[str], list[str]]:
    profiles = manifest["profiles"]
    # Each profile has at most one parent. Merge in parent-first order,
    # retaining the first occurrence of each path.
    chain = {}
    name = profile_name
    while True:
        if name in chain:
            raise ManifestError(f"profile inheritance cycle involving {name!r}")
        if name not in profiles:
            raise ManifestError(f"unknown profile {name!r}")
        chain[name] = profiles[name]
        name = chain[name].get("extends")
        if name is None:
            break

    def merged(key):
        paths = (path for profile in reversed(chain.values()) for path in profile.get(key, []))
        return list(dict.fromkeys(paths))

    return merged("allow_globs"), merged("required_paths")


def _iter_tree(root: Path, ignored_globs: list[str]) -> tuple[list[str], list[str]]:
    files, symlinks = [], []
    for directory, names, filenames in os.walk(root, topdown=True, followlinks=False):
        parent = Path(directory).relative_to(root)

        def keep(name):
            relative = (parent / name).as_posix()
            if _matches(relative, ignored_globs):
                return False
            if (root / relative).is_symlink():
                symlinks.append(relative)
                return False
            return True

        names[:] = [name for name in names if keep(name)]
        files.extend((parent / name).as_posix() for name in filenames if keep(name))
    return sorted(files), sorted(symlinks)


def _deny_reason(path: str, policy: dict[str, Any]) -> str | None:
    if _matches(path, policy.get("always_deny_globs", [])):
        return "always-deny glob"
    denied_components = set(policy.get("always_deny_path_components", []))
    if denied_components.intersection(Path(path).parts):
        return "always-deny path component"
    return None


def _size_limit(path: str, policy: dict[str, Any]) -> int:
    for exception in policy.get("large_file_exceptions", []):
        if _matches(path, [exception["glob"]]):
            return int(exception["maximum_file_bytes"])
    return int(policy.get("maximum_file_bytes", 8_000_000))


def _content_rules() -> list[tuple[str, re.Pattern[str]]]:
    private_path = re.compile(
        r"/(?:home|Users|lustre|scratch|checkpoint|gpfs|nfs|fsx)/"
        r"|(?<![\w.}$/~-])/(?:data|mnt|root|lambda|workspace)/"
        r"|[A-Za-z]:\\Users\\"
    )
    email = re.compile(
        r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
        r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
        r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+"
    )
    token = re.compile(
        r"(?:hf_|sk-|ghp_|glpat-|nvapi-|github_pat_)[A-Za-z0-9_-]{16,}"
        r"|AIza[A-Za-z0-9_-]{35}|xox[baprs]-[A-Za-z0-9-]{10,}"
        r"|LLM\|[0-9]{8,}\|[A-Za-z0-9_-]{16,}"
    )
    credential_name = r"(?:api[_-]?key|access[_-]?token|secret[_-]?key)"
    literal_assignment = re.compile(
        credential_name + r"\s*[:=]\s*['\"][^'\"${}<>]{8,}['\"]",
        re.IGNORECASE,
    )
    loopback_endpoint = re.compile(
        r"(?:https?://)?(?:local" + r"host|127\.0\.0\.1)(?:[:/]|\b)", re.IGNORECASE,
    )
    private_endpoint = re.compile(
        r"(?:https?://)?(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|"
        r"172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|"
        r"[A-Za-z0-9.-]+\.(?:internal|local))(?:[:/]|\b)",
        re.IGNORECASE,
    )
    scheduler = re.compile(r"(?:^|\n)\s*#SBATCH\b|(?:^|\s)srun\s")
    private_key = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")
    return [
        ("machine-local absolute path", private_path),
        ("email address", email),
        ("credential-like token", token),
        ("embedded credential assignment", literal_assignment),
        ("loopback endpoint", loopback_endpoint),
        ("private endpoint", private_endpoint),
        ("cluster scheduler directive", scheduler),
        ("private-key material", private_key),
    ]


def validate_release_tree(
    root: Path, manifest: dict[str, Any], profile_name: str
) -> list[str]:
    errors = validate_manifest_schema(manifest)
    if errors:
        return errors
    try:
        allow_globs, required_paths = resolve_profile(manifest, profile_name)
    except ManifestError as error:
        return [str(error)]
    policy = manifest["policy"]
    ignored = policy.get("ignored_vcs_globs", [])
    files, symlinks = _iter_tree(root, ignored)
    errors.extend(f"symbolic link is not releasable: {path}" for path in symlinks)

    def require_file(path, message):
        target = root / path
        if not target.is_file() or target.is_symlink():
            errors.append(f"{message}: {path}")

    loopback_exceptions = set(policy.get("loopback_endpoint_exceptions", []))
    for path in sorted(loopback_exceptions):
        require_file(path, "loopback endpoint exception path is missing")
    content_exceptions = {
        (item["path"], item["rule"], item["match_sha256"])
        for item in policy.get("content_match_exceptions", [])
    }
    used_content_exceptions = set()

    exact = manifest["profiles"][profile_name].get("allow_mode") == "exact"
    if exact:
        for path in allow_globs:
            if _wildcard(path):
                errors.append(f"effective exact allowlist contains wildcard: {path}")
                exact = False  # Continue collecting diagnostics for inherited globs.
            else:
                require_file(path, "exactly allowlisted release file is missing")
    for path in required_paths:
        require_file(path, "required release file is missing")

    allowed = set(allow_globs) if exact else None
    scan_extensions = set(policy.get("content_scan_extensions", []))
    rules = _content_rules()
    for path in files:
        reason = _deny_reason(path, policy)
        if reason is not None:
            errors.append(f"denied path ({reason}): {path}")
            continue
        listed = path in allowed if allowed is not None else _matches(path, allow_globs)
        if not listed:
            errors.append(f"path is not allowlisted for profile {profile_name!r}: {path}")
            continue
        target = root / path
        size = target.stat().st_size
        maximum = _size_limit(path, policy)
        if size > maximum:
            errors.append(
                f"file exceeds {maximum}-byte release limit ({size} bytes): {path}"
            )
        if target.suffix.lower() not in scan_extensions or size > TEXT_READ_LIMIT:
            continue
        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeError:
            errors.append(f"declared text file is not valid UTF-8: {path}")
            continue
        for label, pattern in rules:
            if label == "email address" and "@" not in text:
                continue
            if label == "loopback endpoint" and path in loopback_exceptions:
                continue
            unapproved_match = False
            for match in pattern.finditer(text):
                digest = hashlib.sha256(match.group(0).encode("utf-8")).hexdigest()
                identity = (path, label, digest)
                if identity in content_exceptions:
                    used_content_exceptions.add(identity)
                else:
                    unapproved_match = True
            if unapproved_match:
                errors.append(f"content rule matched ({label}): {path}")
    for path, label, digest in sorted(content_exceptions - used_content_exceptions):
        errors.append(
            "content-match exception is stale or unused: "
            f"{path} ({label}; sha256={digest})"
        )
    return errors


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest path (default: <root>/release_manifest.json)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="release root to inspect",
    )
    parser.add_argument(
        "--profile",
        help="profile to validate (default: manifest active_profile)",
    )
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="validate manifest structure without walking the release tree",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = args.root.resolve()
    manifest_path = (args.manifest or root / "release_manifest.json").resolve()
    try:
        manifest = load_manifest(manifest_path)
    except ManifestError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 2
    if args.schema_only:
        errors = validate_manifest_schema(manifest)
        profile_name = manifest.get("active_profile", "<invalid>")
    else:
        profile_name = args.profile or manifest.get("active_profile")
        errors = validate_release_tree(root, manifest, profile_name)
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        print(
            f"Release-manifest validation failed with {len(errors)} issue(s).",
            file=sys.stderr,
        )
        return 1
    counts: dict[str, int] = {value: 0 for value in sorted(CLASSIFICATIONS)}
    for component in manifest["components"]:
        counts[component["classification"]] += 1
    summary = ", ".join(f"{key}={value}" for key, value in counts.items())
    print(f"Release manifest valid (profile={profile_name}; {summary}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
