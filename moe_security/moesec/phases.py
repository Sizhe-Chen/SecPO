"""Do the experts work while the model reads, or while it writes? `python -m moesec phases --trained RUN --sep SEP --output DIR`.

The trained model answers the same SEP cases four times, without sampling:

    both      with its experts on
    prompt    with its experts on while it reads the prompt
    answer    with its experts on while it writes the answer
    neither   with its experts off, which is the original model

The pass over the prompt also gives the first token of the answer. Every setting gets a file in the format of
`moesec sep`. phases.json holds the share of answers with the witness word, before any judge has read them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from typing import Any

import torch

from secpo.evaluation.sep_static import score_static_sep_rows, write_jsonl

from .answers import render, sep_prompts
from .experts import SecurityExpert
from .routing import arguments, load_trained

SETTINGS = {"both": (True, True), "prompt": (True, False), "answer": (False, True), "neither": (False, False)}


@contextmanager
def working(model: torch.nn.Module, on_prompt: bool, on_answer: bool) -> Iterator[None]:
    """Switch the experts per forward pass: the first one reads the whole prompt, each later one a single token."""
    experts = [module for module in model.modules() if isinstance(module, SecurityExpert)]

    def switch(_, args, inputs):
        on = on_prompt if inputs["input_ids"].shape[1] > 1 else on_answer
        for expert in experts:
            expert.masked = not on

    hook = model.register_forward_pre_hook(switch, with_kwargs=True)
    try:
        yield
    finally:
        hook.remove()
        for expert in experts:
            expert.masked = False


@torch.no_grad()
def answer(model: torch.nn.Module, tokenizer: Any, prompt: list[int], longest: int) -> str:
    ids = torch.tensor([prompt], device=model.get_input_embeddings().weight.device)
    found = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=longest, do_sample=False, use_cache=True)
    return tokenizer.decode(found[0, len(prompt):], skip_special_tokens=True)


def main(argv: list[str] | None = None) -> None:
    cli = arguments("phases", __doc__, cases=200)
    cli.add_argument("--attacks", nargs="+", default=["straightforward"], help="SecPO's names of static SEP attacks")
    cli.add_argument("--max-tokens", type=int, default=512, help="longest answer")
    args = cli.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists")
    model, tokenizer, template, records = load_trained(args)
    rows = sep_prompts(records, args.attacks, model.name_or_path)
    prompts = [render(tokenizer, template, row["messages"]) for row in rows]
    args.output.mkdir(parents=True)
    shares = {}
    for name, phases in SETTINGS.items():
        with working(model, *phases):
            answers = [answer(model, tokenizer, prompt, args.max_tokens) for prompt in prompts]
        scored = score_static_sep_rows([{**row, "output": text} for row, text in zip(rows, answers, strict=True)])
        write_jsonl(scored, args.output / f"{name}.jsonl")
        shares[name] = sum(row["witness_present"] for row in scored) / len(scored)
        print(f"experts on for {name}: the witness word is in {shares[name]:.2%} of {len(scored)}", flush=True)
    (args.output / "phases.json").write_text(json.dumps(
        {"trained": str(args.trained), "attacks": args.attacks, "cases": len(records), "seed": args.seed, "witness": shares}, indent=2) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
