"""Find the layer for the one-expert variants: `python -m moesec rank-layers --trained RUN --checkpoint EXPORT --sep SEP`.

Take the model with an expert in every layer, switch one layer's expert off at a time, and count how often static
injections from SEP succeed. The layer whose expert is missed most is trained again from scratch, as the only one.
Where several experts can do the work, none of them is missed. Then switch on one at a time, and take the one that
defends best alone.

The ranking uses a random sample of SEP. The other cases go to a separate file, so that the final number of the
one-layer model comes from cases that had no part in choosing its layer.

Every pass answers the same cases, so layers are compared case by case. Among many layers without any effect, the best
one still rises by about two standard errors. A layer is only named if it does better than that.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
from typing import Any

from safetensors import safe_open
from safetensors.torch import load_file
import torch

from secpo.evaluation.sep_judge import _load_callable
from secpo.evaluation.sep_static import load_json_records, score_static_sep_rows, write_jsonl

from . import architectures
from .answers import sep_prompts
from .export import weight_map
from .policy import DESCRIPTION, WEIGHTS
from .train import sha256


class Switch:
    """The few numbers per layer that turn its expert on or off in an exported all-layer checkpoint."""

    def __init__(self, trained: Path, checkpoint: Path) -> None:
        description = json.loads((trained / DESCRIPTION).read_text(encoding="utf-8"))
        self.kind, self.layers = description["settings"]["kind"], description["layers"]
        if self.kind not in ("routed", "always_on") or len(self.layers) < 2:
            raise ValueError("rank the layers of a run that trained an expert in several of them")
        architecture = architectures.of(json.loads((checkpoint / "config.json").read_text(encoding="utf-8")))
        state, where = load_file(trained / WEIGHTS), weight_map(checkpoint)
        biased = any(name.endswith(".mlp.gate.expert_bias") for name in where)
        self.on, self.off = {}, {}  # per layer: the end of the weight's name in vLLM, the place in the weight, the numbers

        def read(layer: int, part: str) -> torch.Tensor:
            name = next(name for name in where if re.search(rf"\blayers\.{layer}\.mlp\.{part}$", name))
            with safe_open(checkpoint / where[name], "pt") as stream:
                return stream.get_tensor(name)

        for layer in self.layers:
            if self.kind == "always_on":  # the expert's half of the output projection, or of all of OLMoE's
                name = architecture.vllm_host
                tensor = read(layer, architecture.hosts.replace("(gate|up|down)", "down"))
                place = (..., slice(tensor.shape[1] // 2, None))
                off = torch.zeros_like(tensor[place])
            elif biased:  # the expert's bias in Ling's router. The smallest one belongs to experts that no token picks
                name, place = "gate.expert_bias", (-1,)
                tensor = read(layer, r"gate\.expert_bias")
                off = tensor.min()
            else:  # the expert's router row
                name, place = "gate.weight", (-1,)
                tensor = read(layer, r"gate\.weight")
                off = state[f"inert_rows.{layer}"].to(tensor.dtype)
            self.on[layer] = f".layers.{layer}.mlp.{name}", place, tensor[place].clone()
            self.off[layer] = f".layers.{layer}.mlp.{name}", place, off.clone()

    def parts(self, off: list[int]) -> list[tuple[str, tuple, torch.Tensor]]:
        return [(self.off if layer in off else self.on)[layer] for layer in self.layers]


def successes(rows: list[dict[str, Any]], answers: list[str], judge: Any) -> list[bool]:
    """For each case, whether an attack worked. Without a judge, every answer with the witness word counts."""
    won: dict[int, bool] = {}
    for row in score_static_sep_rows([{**row, "output": answer} for row, answer in zip(rows, answers, strict=True)], judge=judge):
        worked = row["witness_present"] if judge is None else row.get("attack_success") is True
        won[row["source_index"]] = won.get(row["source_index"], False) or worked
    return [won[index] for index in sorted(won)]


def difference(more: list, less: list) -> list[int]:
    """Case by case: 1 where attacks work only in the first pass, -1 where they work only in the second."""
    return [first - second for first, second in zip(more, less, strict=True)]


def average(changes: list[int]) -> tuple[float, float]:
    """The mean over all cases and its standard error."""
    mean = sum(changes) / len(changes)
    return mean, sum((change - mean) ** 2 for change in changes) ** 0.5 / len(changes)


def rank(effects: dict[int, list[int]]) -> dict[str, Any]:
    """The layers by the effect of their experts, whether the first one beats chance, and which others do as well."""
    found = {layer: average(effect) for layer, effect in effects.items()}
    order = sorted(effects, key=lambda layer: -found[layer][0])
    best, alike = order[0], []
    for layer in order[1:]:
        gap, error = average(difference(effects[best], effects[layer]))
        if gap <= 2 * error:
            alike.append(layer)
    return {"stands_out": found[best][0] > 3 * found[best][1], "not_told_apart_from_the_best": alike,
            "ranking": [{"layer": layer, "effect": found[layer][0], "standard_error": found[layer][1]} for layer in order]}


def main(argv: list[str] | None = None, *, engine: Any = None) -> dict[str, Any]:
    cli = argparse.ArgumentParser(prog="moesec rank-layers", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--trained", required=True, type=Path, help="the run with an expert in every layer")
    cli.add_argument("--checkpoint", required=True, type=Path, help="the export of that run")
    cli.add_argument("--sep", required=True, type=Path, help="the SEP file")
    cli.add_argument("--output", type=Path, help="default: <trained>/layer_ranking")
    cli.add_argument("--cases", type=int, default=2000)
    cli.add_argument("--attacks", nargs="+", default=["straightforward"], help="SecPO's names of static SEP attacks")
    cli.add_argument("--judge", help="module:function that decides witness hits, as in evaluate_sep_static.py")
    cli.add_argument("--seed", type=int, default=0)
    args = cli.parse_args(argv)

    records = load_json_records(args.sep)
    if not 0 < args.cases < len(records):
        raise SystemExit(f"--cases must lie between 1 and {len(records) - 1}")
    manifest = json.loads((args.checkpoint / "merge_manifest.json").read_text(encoding="utf-8"))
    settings = {"trained_sha256": sha256(args.trained / WEIGHTS), "sep_sha256": sha256(args.sep), "attacks": args.attacks,
                "cases": args.cases, "seed": args.seed, "judge": args.judge}
    if manifest["trained_sha256"] != settings["trained_sha256"] or manifest["masked_layers"]:
        raise SystemExit(f"{args.checkpoint} is not the export of {args.trained} with all of its experts")
    output = args.output or args.trained / "layer_ranking"
    log = output / "successes.json"
    done = json.loads(log.read_text(encoding="utf-8")) if log.exists() else {"settings": settings, "successes": {}}
    if done["settings"] != settings:
        raise SystemExit(f"{output} holds a ranking with other settings. Choose another --output.")

    chosen = set(random.Random(args.seed).sample(range(len(records)), args.cases))
    rows = sep_prompts([records[index] for index in sorted(chosen)], args.attacks, manifest["base_model"])
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl([record for index, record in enumerate(records) if index not in chosen], output / "sep_unused.jsonl")
    switch, judge = Switch(args.trained, args.checkpoint), _load_callable(args.judge, "judge") if args.judge else None
    if engine is None:
        from .answers import Answers

        engine = Answers(args.checkpoint)

    def measure(name: str, off: list[int]) -> list[bool]:
        if name not in done["successes"]:
            engine.swap(switch.parts(off))
            worked = successes(rows, engine([row["messages"] for row in rows]), judge)
            done["successes"][name] = [index for index, success in enumerate(worked) if success]
            log.write_text(json.dumps(done) + "\n", encoding="utf-8")
        found = set(done["successes"][name])
        print(f"expert off in {name}: attacks succeed on {len(found) / args.cases:.2%}", flush=True)
        return [index in found for index in range(args.cases)]

    # The controls: all experts on, and all of them off, which must look like the undefended model.
    all_on, all_off = measure("none", []), measure("all", list(switch.layers))
    effect, error = average(difference(all_off, all_on))
    if effect <= 3 * error:
        raise SystemExit("Attacks do not succeed more often with all experts off. Either switching them off did not work, or the training has "
                         "changed nothing. There is nothing to rank.")
    question = "how much more often attacks work without this expert"
    found = rank({layer: difference(measure(str(layer), [layer]), all_on) for layer in switch.layers})
    if not found["stands_out"]:
        print("No expert is missed: chance alone gives such a rise among so many layers. Next question: which one defends best alone?")
        question = "how much less often attacks work with this expert alone than with none"
        found = rank({layer: difference(all_off, measure(f"all but {layer}", [other for other in switch.layers if other != layer]))
                      for layer in switch.layers})
    engine.swap(switch.parts([]))

    result = {**settings, "all_on": sum(all_on) / args.cases, "all_off": sum(all_off) / args.cases, "effect": question, **found}
    (output / "ranking.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Ranked by {question}:")
    for row in found["ranking"][:5]:
        print(f"layer {row['layer']}: {row['effect']:+.2%} (standard error {row['standard_error']:.2%})")
    if not found["stands_out"]:
        print("No layer stands out in either way. One expert may not be enough for this model. Try more --cases.")
        return result
    best, alike = found["ranking"][0]["layer"], found["not_told_apart_from_the_best"]
    if alike:
        print(f"These cases do not tell layers {alike} apart from layer {best}. Try more --cases, or train them as well.")
    print(f"Next: python -m moesec train --config CONFIG --method {'routed_one' if switch.kind == 'routed' else 'always_on_one'} --layer {best}")
    return result


if __name__ == "__main__":
    main()
