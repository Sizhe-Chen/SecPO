"""Print what each method trains: `python -m moesec describe --config CONFIG`. Needs no weights and no GPU."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import config as configs
from .architectures import empty_model, load_config, moe_layers
from .policy import attach, count_trainable


def main(argv: list[str] | None = None, *, architecture=None) -> dict[str, int]:
    cli = argparse.ArgumentParser(prog="moesec describe", description=__doc__)
    cli.add_argument("--config", required=True, type=Path)
    args = cli.parse_args(argv)
    sizes = {}
    print(f"{'method':<18}{'trained parameters':>20}{'learning rate':>16}  what trains")
    for name in configs.method_names(args.config):
        recipe, method = configs.load(args.config, name)
        architecture = architecture or load_config(recipe.model_name_or_path, recipe.model_revision)
        model, layers = empty_model(architecture), ()
        if method.kind in ("routed", "always_on"):
            layers = method.choose_layers(moe_layers(model), moe_layers(model)[0] if method.layers == "one" else None)
        policy = attach(model, method, layers=layers, token_ids=list(range(method.tokens)))
        sizes[name] = count_trainable(policy)
        everywhere = " and shared experts" if any("shared_expert" in key for key, _ in model.named_parameters()) else ""
        what = {"lora": f"rank {method.rank} on attention{everywhere}"
                        + (f", rank {method.expert_rank} on every routed expert" if method.expert_rank else ""),
                "defensive_token": f"{method.tokens} embeddings in front of the input",
                "routed": f"one routed expert and its router row in {len(layers)} layer(s)",
                "always_on": f"one always-on expert in {len(layers)} layer(s)"}[method.kind]
        print(f"{name:<18}{sizes[name]:>20,}{recipe.learning_rate:>16g}  {what}")
    return sizes


if __name__ == "__main__":
    main()
