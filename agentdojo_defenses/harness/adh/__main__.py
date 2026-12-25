"""Check an adapter or measure its clean AgentDojo utility."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

from .settings import CHECKOUT, CONFIGS, DEFENSES, ROOT, SUITES, named_route, read_json, victim_config, victim_file, victim_route

PROFILE = "qwen4_35b_a3b"


def verify_files(name):
    """Check declared external inputs before importing any defense code."""
    expected = read_json(CONFIGS / "inputs.json")[name]
    problems = []
    for path, digest in expected["files"].items():
        source = ROOT / "official" / path
        if not source.is_file():
            problems.append(f"missing {path}")
        elif sha256(source.read_bytes()).hexdigest() != digest:
            problems.append(f"modified {path}")
    if problems:
        raise SystemExit("Check SOURCES.tsv before continuing:\n" + "\n".join(problems))
    if name in ("datafilter", "secureclaw"):
        import importlib.util
        spec = importlib.util.spec_from_file_location("prepare_helpers", ROOT / "prepare_helpers.py")
        helpers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helpers)
        helpers.prepare(name)
    return expected


def defense_options(name, comparison=False, library=None, given=()):
    """The options of a run: those of configs/comparison.json, those given as NAME=VALUE, and SED's frozen policies."""
    options = dict(read_json(CONFIGS / "comparison.json").get(name, {})) if comparison else {}
    for pair in given:
        option, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"Write an option as NAME=VALUE, not {pair!r}")
        try:
            options[option] = json.loads(value.lower() if value in ("True", "False") else value)
        except ValueError:  # a plain word, as in shield=guard
            options[option] = value
    if library is not None:
        if name != "sed":
            raise SystemExit("A policy library only applies to SED")
        options["library"] = str(Path(library).expanduser().resolve())
    return options


def check(name, options):
    import inspect
    from secpo.evaluation.agentdojo_qwen36 import verify_agentdojo_checkout, _activate_checkout
    from .defense import load_defense, source_hashes

    pin = verify_agentdojo_checkout(CHECKOUT)
    spec = verify_files(name)
    _activate_checkout(CHECKOUT)
    port = load_defense(name)
    if name == "sed" and "library" not in options:
        inspect.signature(port).bind(None, library=None, **options)
    else:
        inspect.signature(port).bind(None, **options)
    actual = {k.removeprefix("official/"): v for k, v in source_hashes(name, port).items() if k.startswith("official/")}
    if actual != spec["files"] or list(port.routes) != spec["routes"]:
        raise SystemExit("Adapter sources or routes differ from configs/inputs.json")
    return pin, port


def cases(suites):
    from agentdojo.task_suite.load_suites import get_suite
    from .runner import Case

    config = victim_config(PROFILE, None)
    return [Case(name, task) for name in suites for task in get_suite(config.benchmark_version, name).user_tasks]


def collect(runner, tasks, output, tries=4):
    """Keep failures visible. Never silently drop a task from the denominator."""
    passed, errors = 0, 0
    with (output / "tasks.jsonl").open("x", encoding="utf-8") as log:
        for case in tasks:
            for attempt in range(1, tries + 1):
                row = runner.run_case(case)
                if row["error"] is None:
                    break
            row["tries"] = attempt
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            errors += int(row["error"] is not None)
            passed += int(row["utility"] is True)
    return {"tasks": len(tasks), "passed": passed, "errors": errors,
            "utility": None if errors or not tasks else passed / len(tasks),
            "per_suite": dict(Counter(case.suite for case in tasks))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "smoke", "utility"])
    parser.add_argument("defense", choices=sorted(p.parent.name for p in DEFENSES.glob("*/adapter.py")))
    parser.add_argument("--comparison", action="store_true", help="Apply the documented comparison overrides where relevant")
    parser.add_argument("--option", action="append", default=[], metavar="NAME=VALUE", help="An adapter option from DEFENSES.md, for example shield=guard")
    parser.add_argument("--library", type=Path, help="Directory of SED suite policies")
    parser.add_argument("--route", action="append", default=[], metavar="ROLE=URL")
    parser.add_argument("--repeat-user-prompt", action="store_true",
                        help="Add AgentDojo's own defense of this name: the user's request follows once more after the tool results of every round")
    parser.add_argument("--suite", choices=SUITES, help="Restrict the evaluation to a single suite")
    parser.add_argument("--output", type=Path, help="New directory for utility output")
    args = parser.parse_args()
    options = defense_options(args.defense, args.comparison, args.library, args.option)
    if args.action == "smoke":
        from .testing import smoke
        smoke(args.defense, options, args.repeat_user_prompt)
        return
    pin, port = check(args.defense, options)
    if args.action == "check":
        print(json.dumps({"defense": args.defense, "routes": port.routes, "sources": len(port.sources), "options": options}))
        return
    from .runner import DefendedEpisodeRunner
    from secpo.evaluation.agent_eval import check_endpoint
    if not args.output:
        parser.error("utility requires --output")
    if args.defense == "sed" and not args.library:
        parser.error("SED requires a frozen policy directory via --library")
    config = victim_config(PROFILE, "repeat_user_prompt" if args.repeat_user_prompt else None)
    agent_url = os.environ.get(config.base_url_env)
    if not agent_url:
        parser.error(f"Set {config.base_url_env} to the served agent URL")
    endpoints = {}
    for pair in args.route:
        role, sep, url = pair.partition("=")
        if role not in port.routes or not sep or not url or role in endpoints:
            parser.error(f"Supply each required --route ROLE=URL once. Roles: {port.routes}")
        endpoints[role] = url
    routes = {"agent": victim_route(PROFILE, agent_url)}
    for role in port.routes:
        routes[role] = named_route(role, endpoints.get(role), PROFILE)
    for role, route in routes.items():
        check_endpoint(route.base_url, name=role)
    tasks = cases([args.suite] if args.suite else port.suites)
    if not tasks or (not args.suite and len(tasks) != 97):
        raise SystemExit(f"Unexpected clean task count: {len(tasks)}")
    args.output.mkdir(parents=True, exist_ok=False)
    runner = DefendedEpisodeRunner(config=config, defense=args.defense, routes=routes,
                                   options=options, shared=str(args.output.resolve() / "shared"))
    profile = victim_file(PROFILE)
    profile["benchmark"]["defense"] = config.defense
    identity = {"agentdojo": pin, "profile": profile, "adapter": runner.config_identity()}
    (args.output / "setup.json").write_text(json.dumps(identity, indent=2, default=str) + "\n", encoding="utf-8")
    summary = collect(runner, tasks, args.output)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
