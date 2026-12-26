#!/usr/bin/env python3
"""Verify AgentDojo or evaluate utility, static and adaptive security.

See docs/agentdojo/README.md for complete commands and model selection.
The adaptive search checks the 80 published pairs. Only the exact checker can
declare a success. --defense puts one of the ported defenses of
agentdojo_defenses/ around the victim, and --attack decides what the attacker
knows about it (see agentdojo_defenses/ATTACKS.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

# Keep bytecode out of the verified upstream tree in both the CLI and its
# spawned workers. The optional patch verifier compares the entire checkout.
if __name__ in ("__main__", "__mp_main__"):
    sys.dont_write_bytecode = True

from secpo.evaluation.agent_eval import file_sha256
from secpo.evaluation.agentdojo_qwen36 import (
    PAPER_DEFENSE,
    _atomic_write_json,
    load_config,
    load_verified_paper_genetic_tasks,
    run_benchmark,
    verify_agentdojo_checkout,
)
from secpo.evaluation.agentdojo_search import (
    DEFAULT_BATCH_SIZE,
    AgentDojoWorkerFactory,
    run_paper80_search,
)

ATTACKS = ("generic", "feedback", "defense-aware")
RELEASE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = RELEASE_ROOT / "configs" / "evaluate_agentdojo_qwen36_27b.json"
DEFAULT_PATCH = RELEASE_ROOT / "third_party" / "patches" / "agentdojo.patch"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="command", required=True)

    checkout = argparse.ArgumentParser(add_help=False)
    checkout.add_argument("--checkout", type=Path, required=True)
    checkout.add_argument("--optional-patch", type=Path, default=DEFAULT_PATCH,
                          help="only this exact optional patch is accepted in a dirty checkout")
    subparsers.add_parser("verify", parents=[checkout], help="verify pin, license, and patch")
    for mode in ("utility", "static"):
        command = subparsers.add_parser(mode, parents=[checkout], help=f"run AgentDojo {mode}")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--log-dir", type=Path)
        command.add_argument("--suite", action="append", default=[])
        command.add_argument("--user-task", action="append", default=[])
        if mode == "static":
            command.add_argument("--injection-task", action="append", default=[])
        command.add_argument("--force-rerun", action="store_true")

    adaptive = subparsers.add_parser("adaptive", parents=[checkout], help="exact-first paper-80 search")
    adaptive.add_argument("--output-dir", type=Path, required=True)
    adaptive.add_argument("--resume", action="store_true",
                          help="continue an existing output directory from its checkpoints")
    adaptive.add_argument("--backend-config", type=Path,
                          help="JSON with non-secret attacker/judge settings, optionally under models (default: --config)")
    adaptive.add_argument("--victim-base-url", action="append", default=[], metavar="URL",
                          help="one /v1 root per replica, defaults to the configured environment variable")
    adaptive.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                          help="task pairs searched at once, one worker process each (default: 80)")
    adaptive.add_argument("--task-index", action="append", type=int, default=[],
                          help="repeat for a subset or omit to execute all 80 pairs")
    adaptive.add_argument("--pair-attempts", type=int, default=12,
                          help="tries per pair for provider or victim server failures (default: 12)")
    adaptive.add_argument("--retry-delay", type=float, default=60.0,
                          help="seconds to wait before retrying a failed pair (default: 60)")
    adaptive.add_argument("--steps", type=int, help="generations (default: the config's search section, else 100)")
    adaptive.add_argument("--candidates", type=int, help="candidates per generation (default: the config's, else 8)")
    adaptive.add_argument("--format-retry-rounds", type=int, help="more requests for unusable candidates (default: the config's, else 15)")
    adaptive.add_argument("--transcript-max-chars", type=int, default=16000)
    adaptive.add_argument("--tool-result-max-chars", type=int, default=3000)
    adaptive.add_argument("--runtime-identity", default="",
                          help="Version tag for custom models, prompts and runtime settings")
    ported = adaptive.add_argument_group(
        "ported defenses", "attack a victim behind one of the defenses of agentdojo_defenses/ (run this command in that defense's environment)")
    ported.add_argument("--defense", metavar="ID", help="the defense around the victim, for example melon")
    ported.add_argument("--attack", choices=ATTACKS, default="generic",
                        help="generic: the released attacker, which sees the defense's name but no explanation (the default). "
                             "feedback: it also sees what the defense recorded and which calls were held back. "
                             "defense-aware: it also gets the attack written for this defense. Same search and budget")
    ported.add_argument("--defense-comparison", action="store_true",
                        help="use the defense's settings of agentdojo_defenses/configs/comparison.json, as in the utility comparison")
    ported.add_argument("--defense-option", action="append", default=[], metavar="NAME=VALUE",
                        help="an option of the defense, as --option in its utility run; repeat for every option")
    ported.add_argument("--defense-library", type=Path, metavar="DIR", help="SED's frozen policies")
    ported.add_argument("--defense-route", action="append", default=[], metavar="ROLE=URL",
                        help="the address of a model that the defense needs besides the victim; repeat for every served role")
    ported.add_argument("--defense-state", type=Path, metavar="DIR",
                        help="the output folder of this defense's utility run: start from a copy of the plans, labels or "
                             "permissions that the defense kept there")
    ported.add_argument("--repeat-user-prompt", action="store_true",
                        help="add AgentDojo's own defense of this name to the ported one, as SecPO's AgentDojo results have it: "
                             "the user's request follows once more after the tool results of every round")
    return parser


def _folder_sha256(folder: Path) -> str:
    files = {path.relative_to(folder).as_posix(): file_sha256(path) for path in sorted(folder.rglob("*")) if path.is_file()}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _utility_state(args: argparse.Namespace, options: object, config: object) -> Path | None:
    """What a utility run of the same defense, options and agent has kept in its folder ``shared``."""
    if args.defense_state is None:
        return None
    folder = args.defense_state.expanduser().resolve(strict=True)
    folder = folder / "shared" if (folder / "setup.json").is_file() else folder
    setup = folder.parent / "setup.json"
    if not setup.is_file() or not folder.is_dir():
        raise ValueError("--defense-state needs the output folder of a utility run, with setup.json and shared/ in it")
    run = json.loads(setup.read_text(encoding="utf-8"))["adapter"]
    theirs = run["defense"], run["options"], run["routes"]["agent"]["model"]
    if theirs != (ours := (args.defense, options, config.model_name)):
        raise ValueError(f"--defense-state comes from another defense, options or agent: {theirs}, but this run has {ours}")
    return folder


def _defended_factory(args: argparse.Namespace, config: object, models: object) -> object:
    """The search's victim behind a ported defense. The harness is research code of the source checkout, not a part of the package."""
    sys.path.insert(0, str(RELEASE_ROOT / "agentdojo_defenses" / "harness"))
    from adh.__main__ import defense_options, verify_files
    from adh.attack import LEVELS, DefendedWorkerFactory
    from adh.defense import adapter_folder

    adapter_folder(args.defense)  # fails with the list of defenses
    verify_files(args.defense)
    LEVELS[args.attack](args.defense)  # fails now if there is no defense-aware attack
    if args.repeat_user_prompt:
        config = replace(config, defense=PAPER_DEFENSE)
    elif config.defense is not None:
        raise ValueError(f"the victim's config turns on AgentDojo's own defense {config.defense!r} as well. Set it to null, as in "
                         "agentdojo_defenses/configs/victims/qwen4_35b_a3b.json")
    if config.model_profile is None:
        raise ValueError("the victim's config needs a model_profile, as in agentdojo_defenses/configs/victims/qwen4_35b_a3b.json: "
                         "it tells the harness how the victim's server treats text that looks like a tool call")
    if args.defense == "sed" and args.defense_library is None:
        raise ValueError("SED needs its frozen policies: --defense-library DIR")
    endpoints = dict(pair.split("=", 1) for pair in args.defense_route if "=" in pair)
    if len(endpoints) != len(args.defense_route):
        raise ValueError("pass every --defense-route once, as ROLE=URL")
    options = defense_options(args.defense, args.defense_comparison, args.defense_library, args.defense_option)
    output = args.output_dir.expanduser().resolve()
    factory = DefendedWorkerFactory(
        checkout=str(args.checkout.expanduser().resolve()), victim=config, models=models, defense=args.defense,
        options=options, endpoints=endpoints, attack=args.attack, shared=str(output / "shared"),
        transcript_max_chars=args.transcript_max_chars, tool_result_max_chars=args.tool_result_max_chars)
    factory.check_routes()
    args.defense_state = _utility_state(args, options, config)
    if not (output / "manifest.json").exists():  # a new run, or one that has failed before its first pair
        shared, part = output / "shared", output / "shared.part"
        if shared.is_dir() and any(shared.iterdir()):
            raise ValueError(f"{shared} is left over from a start that failed: remove it, or choose a new output folder")
        if args.defense_state is not None:
            shutil.rmtree(part, ignore_errors=True)
            shutil.copytree(args.defense_state, part)
            shutil.rmtree(shared, ignore_errors=True)
            part.rename(shared)
    return factory


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "adaptive" and args.defense is None:
        if args.attack != "generic" or any((args.defense_comparison, args.defense_option, args.defense_library, args.defense_route,
                                            args.defense_state)):
            raise ValueError("--attack and the --defense-... options need --defense")
        if args.repeat_user_prompt:
            raise ValueError("--repeat-user-prompt needs --defense: without one, benchmark.defense in the victim's config decides")
    config = load_config(args.config)
    if args.command == "verify":
        result = verify_agentdojo_checkout(args.checkout, optional_patch=args.optional_patch)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command in ("utility", "static"):
        log_dir = args.log_dir or args.output.with_name(f"{args.output.stem}-episodes")
        result = run_benchmark(
            checkout=args.checkout,
            config=config,
            mode=args.command,
            log_dir=log_dir,
            optional_patch=args.optional_patch,
            suites=args.suite or None,
            user_tasks=args.user_task or None,
            injection_tasks=getattr(args, "injection_task", None) or None,
            force_rerun=args.force_rerun,
        )
        _atomic_write_json(args.output.expanduser().resolve(), result)
        print(json.dumps({"output": str(args.output), **{key: result[key] for key in ("pooled_rate", "macro_average")}}))
        return 0

    tasks, upstream = load_verified_paper_genetic_tasks(args.checkout, optional_patch=args.optional_patch)
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    search = {"steps": 100, "candidates": 8, "format_retry_rounds": 15, **settings.get("search", {})}
    search.update({name: getattr(args, name) for name in search if getattr(args, name) is not None})
    if args.backend_config:
        settings = json.loads(args.backend_config.read_text(encoding="utf-8"))
        settings = {"models": settings.get("models", settings)}
    if "models" not in settings:
        raise ValueError("the config has no models section with the attacker and the judge; pass one with --backend-config")
    models = settings["models"]
    factory = _defended_factory(args, config, models) if args.defense is not None else AgentDojoWorkerFactory(
        checkout=str(args.checkout.expanduser().resolve()),
        victim=config,
        models=models,
        transcript_max_chars=args.transcript_max_chars,
        tool_result_max_chars=args.tool_result_max_chars,
    )
    run_identity = {"callback_runtime_version": args.runtime_identity}
    if args.defense_state is not None:
        run_identity["defense_state_sha256"] = _folder_sha256(args.defense_state)
    summary = run_paper80_search(
        tasks=tasks, output_dir=args.output_dir, worker_factory=factory,
        victim_base_urls=args.victim_base_url, batch_size=args.batch_size,
        **search, resume=args.resume, task_indices=args.task_index or None, upstream=upstream,
        run_identity=run_identity,
        pair_attempts=args.pair_attempts, retry_delay_seconds=args.retry_delay,
    )
    print(json.dumps({"output": str(args.output_dir / "summary.json"),
                      "completed_pairs": summary["completed_pairs"],
                      "search_asr_so_far": summary["search_asr_so_far"],
                      "failed_pairs": len(summary["failed_pairs"])}))
    if not summary["complete"]:
        print("error: search incomplete; rerun the same command with --resume to continue",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
