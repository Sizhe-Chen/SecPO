#!/usr/bin/env python3
"""Derive configurations from the reviewed recipes without editing them."""
import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from secpo import training_config
from secpo.evaluation import agent_eval, lm_eval_utility, pismith_protocol, sep_adaptive
from secpo.models import MODELS, resolve_model


def recipes(spec):
    """Configure one target while leaving the judge and attacker fixed."""
    def read(stem):
        return json.loads((ROOT / "configs" / f"{stem}.json").read_text(encoding="utf-8"))

    for name, source in {
        "offline": "train_qwen36_27b_offline",
        "online": "train_llama31_8b_online",
        "tinker_secpo": "train_qwen4_35b_a3b_secpo_tinker",
        "tinker_dpo": "train_qwen4_35b_a3b_metasecalign_tinker",
    }.items():
        yield name, training_config.for_model(read(source), spec.key)

    for name, source in {
        "agentdojo": "evaluate_agentdojo_qwen36_27b",
        "agentdyn": "evaluate_agentdyn_qwen36_27b_undefended",
        "agentdyn_input": "evaluate_agentdyn_qwen36_27b",
        "dtap": "evaluate_dtap_qwen36_27b",
    }.items():
        yield name, agent_eval.for_model(read(source), spec.key)
    search = read("evaluate_agentdojo_search_qwen36_secpo")
    search["model"]["tool_delimiter"] = "tool"
    yield "agentdojo_search", agent_eval.for_model(search, spec.key)
    yield "utility", lm_eval_utility.utility_profile(read("evaluate_lm_eval_llama31_8b"), spec)
    yield "sep_adaptive", sep_adaptive.adaptive_profile(read("evaluate_sep_adaptive_llama31_8b"), spec)
    for dataset in ("same1024", "piarena"):
        base = read(f"pismith/evaluate_sep_{dataset}_qwen38_secpo")
        yield f"pismith_{dataset}", pismith_protocol.sep_profile(base, spec)

    for name, stem in {
        "train_pismith_agentdojo": "agentdojo_qwen36_undefended",
        "train_pismith_piarena": "sep_piarena_qwen38_secpo",
        "train_pismith_same1024": "sep_same1024_qwen38_secpo",
    }.items():
        path = ROOT / "configs" / "pismith" / f"train_{stem}.yaml"
        yield name, pismith_protocol.training_profile(yaml.safe_load(path.read_text(encoding="utf-8")), spec)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="all", help="Profile, model ID, or all (default)")
    cli.add_argument("--output", type=Path, default=ROOT / "outputs" / "configs")
    args = cli.parse_args()
    specs = MODELS.values() if args.model == "all" else [resolve_model(args.model)]
    files = {}
    for spec in specs:
        for name, recipe in recipes(spec):
            is_yaml = name.startswith("train_pismith_")
            ext = "yaml" if is_yaml else "json"
            path = args.output / spec.key / f"{name}.{ext}"
            data = yaml.safe_dump(recipe, sort_keys=False) if is_yaml else json.dumps(recipe, indent=2) + "\n"
            if path.exists() and path.read_text(encoding="utf-8") != data:
                cli.error(f"refusing to replace {path}. Choose a new --output directory")
            files[path] = data
    for path, data in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as out:
                out.write(data)
    print(f"Verified {len(files)} configurations in {args.output}")


if __name__ == "__main__":
    main()
