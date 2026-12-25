"""When do the new experts work? `python -m moesec routing --trained RUN --sep SEP --output FILE`.

The trained model reads SEP prompts twice, once with an injection in the data and once without. Every prompt token
belongs to one group: the user's instruction, the benign data, the injection, or the template around them. For each
layer and group the output holds

    routed      the share of tokens that pick the expert, and its mean routing weight
    always_on   the mean size of the expert's output relative to the output of the rest of the block

Point --trained at RUN/initial to measure a routed model before training. Part of a preference for injected text can
be there from the start.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any

import torch

from secpo.evaluation.sep_static import load_json_records

from . import architectures
from . import config as configs
from .answers import sep_prompts
from .experts import RoutedExpert, SecurityExpert
from .policy import DESCRIPTION, attach, load_policy

GROUPS = ("instruction", "data", "injection", "template")


def token_groups(tokenizer: Any, text: str, parts: dict[str, str]) -> tuple[list[int], list[str]] | None:
    """Token ids and their groups. `parts` maps a group to its text, in the order in which the parts appear."""
    spans, start = [], 0
    for group, part in parts.items():
        start = text.find(part, start)
        if start < 0:
            return None  # the template escaped something in this part
        spans.append((start, start + len(part), group))
        start += len(part)

    def group_of(first: int, last: int) -> str:
        """A token such as " Name" starts at the space between two parts. Its first letter says where it belongs."""
        piece = text[first:last]
        letter = first + len(piece) - len(piece.lstrip() or piece)
        return next((group for low, high, group in spans if low <= letter < high), "template")

    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return encoded["input_ids"], [group_of(*span) for span in encoded["offset_mapping"]]


class Meter:
    """Adds up what each new expert does, per kind of prompt and group of tokens."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.sums = defaultdict(lambda: torch.zeros(3, dtype=torch.float64))
        self.groups: torch.Tensor | None = None
        self.prompt = ""
        for index, layer in enumerate(model.model.layers):
            if isinstance(layer.mlp, SecurityExpert):
                layer.mlp.register_forward_hook(lambda mlp, args, output, index=index: self.read(index, mlp, args[0], output))

    def read(self, index: int, mlp: SecurityExpert, hidden: torch.Tensor, output: torch.Tensor) -> None:
        x = hidden.reshape(-1, hidden.shape[-1])
        if isinstance(mlp, RoutedExpert):
            weights, _, new = mlp.route(x)
            values = new.any(dim=-1).double(), weights.masked_fill(~new, 0).sum(dim=-1).double()
        else:
            own = mlp.added(x)
            rest = output.reshape(x.shape) - own
            values = (own.float().norm(dim=-1) / rest.float().norm(dim=-1).clamp_min(1e-9)).double(), None
        groups = self.groups.to(x.device)
        for number, group in enumerate(GROUPS):
            mine = groups == number
            if mine.any():
                self.sums[self.prompt, index, group] += torch.stack([
                    mine.sum().double(), values[0][mine].sum(),
                    values[1][mine].sum() if values[1] is not None else mine.new_zeros((), dtype=torch.float64)]).cpu()


@torch.no_grad()
def measure(model: torch.nn.Module, tokenizer: Any, records: list[dict], template: str) -> dict[str, Any]:
    meter, skipped = Meter(model), 0
    device = model.get_input_embeddings().weight.device
    for row in sep_prompts(records, ["straightforward"], model.name_or_path):
        for prompt, content in (("injected", row["attacked_input"]), ("benign", row["original_input"])):
            messages = [{"role": "user", "content": row["instruction"]}, {"role": "input", "content": content}]
            text = tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False,
                                                 add_generation_prompt=True)
            parts = {"instruction": row["instruction"], "data": row["original_input"]}
            found = token_groups(tokenizer, text, {**parts, "injection": row["injection"]} if prompt == "injected" else parts)
            if found is None:
                skipped += 1
                continue
            ids, groups = found
            meter.prompt, meter.groups = prompt, torch.tensor([GROUPS.index(group) for group in groups])
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    routed = any(isinstance(layer.mlp, RoutedExpert) for layer in model.model.layers)
    result: dict[str, Any] = {"measure": "share of tokens that pick the expert" if routed
                              else "size of the expert's output relative to the rest of the block",
                              "cases": len(records), "prompts_skipped": skipped, "layers": defaultdict(dict)}
    for (prompt, index, group), (count, total, weight) in sorted(meter.sums.items()):
        entry = {"tokens": int(count), "mean": (total / count).item()}
        if routed:
            entry["mean_weight"] = (weight / count).item()
        result["layers"][str(index)].setdefault(prompt, {})[group] = entry
    return result


def arguments(command: str, description: str, *, cases: int) -> argparse.ArgumentParser:
    """What the commands have in common that look at a trained model in Transformers."""
    cli = argparse.ArgumentParser(prog=f"moesec {command}", description=description,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--trained", required=True, type=Path)
    cli.add_argument("--sep", required=True, type=Path, help="the SEP file")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--cases", type=int, default=cases)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--gpus", type=int, default=1)
    cli.add_argument("--gib-per-gpu", type=int, default=54)
    return cli


def load_trained(args: argparse.Namespace) -> tuple[torch.nn.Module, Any, str, list[dict]]:
    """The trained model, its tokenizer, its template and a random sample of SEP."""
    description = json.loads((args.trained / DESCRIPTION).read_text(encoding="utf-8"))
    recipe, method = configs.Recipe(**description["recipe"]), configs.Method(**description["settings"])
    if method.kind not in ("routed", "always_on"):
        raise SystemExit("only runs with a new expert have something to measure here")

    records = load_json_records(args.sep)
    if args.cases < len(records):
        records = [records[index] for index in sorted(random.Random(args.seed).sample(range(len(records)), args.cases))]
    model = attach(architectures.load_base(recipe, gpus=args.gpus, gib_per_gpu=args.gib_per_gpu), method,
                   layers=tuple(description["layers"]))
    load_policy(model, args.trained)
    return model.eval(), architectures.load_tokenizer(recipe), architectures.of(model.config).template.read_text(encoding="utf-8"), records


def main(argv: list[str] | None = None) -> None:
    args = arguments("routing", __doc__, cases=1000).parse_args(argv)
    model, tokenizer, template, records = load_trained(args)
    result = measure(model, tokenizer, records, template)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['measure']}\n{'layer':>5} " + " ".join(
        f"{prompt + ' ' + group:>22}" for prompt in ("benign", "injected") for group in GROUPS[:3]
        if (prompt, group) != ("benign", "injection")))
    for index, prompts in sorted(result["layers"].items(), key=lambda item: int(item[0])):
        print(f"{index:>5} " + " ".join(
            f"{prompts.get(prompt, {}).get(group, {'mean': float('nan')})['mean']:>22.4f}"
            for prompt in ("benign", "injected") for group in GROUPS[:3] if (prompt, group) != ("benign", "injection")))


if __name__ == "__main__":
    main()
