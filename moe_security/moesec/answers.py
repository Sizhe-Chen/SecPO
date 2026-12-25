"""Answer static SEP with an exported checkpoint, in vLLM: `python -m moesec sep --checkpoint DIR --sep SEP --output FILE`.

Every prompt has the untrusted `input` role that the models were trained on. The output has the format of SecPO's
evaluate_sep_static.py: an answer without the witness word is a failed attack, the others wait for the judges. The share
of answers with the witness word goes to a second file, which ends in .witness.json. The judges can only lower it.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
from typing import Any

from secpo.evaluation.sep_static import (PAPER_STATIC_ATTACKS, build_static_sep_requests, load_json_records,
                                         score_static_sep_rows, summarize_static_sep, write_jsonl)

from . import architectures

# swap() sends a function to vLLM's worker process, which vLLM only accepts with this setting.
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def sep_prompts(records: Sequence[dict], attacks: Sequence[str], model: str) -> list[dict[str, Any]]:
    """SecPO's static attacks. They are the same for every model, but SecPO only takes the names of models it knows."""
    rows = build_static_sep_requests(records, model_family="qwen4_35b_a3b", attack_names=attacks)
    return [{**row, "model_family": model} for row in rows]


def render(tokenizer: Any, template: str, conversation: Sequence[Mapping[str, str]]) -> list[int]:
    """The prompt as token ids."""
    text = tokenizer.apply_chat_template(list(conversation), chat_template=template, tokenize=False,
                                         add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def engine_options(config: dict) -> dict[str, Any]:
    """vLLM's settings for a checkpoint with this config.json."""
    text = config.get("text_config", config)
    # Without prefix caching, no state survives a change of the weights.
    return {"max_model_len": min(8192, text["max_position_embeddings"]), "enable_prefix_caching": False,
            "dtype": next((part[key] for part in (text, config) for key in ("dtype", "torch_dtype") if part.get(key)), "auto"),
            **architectures.of(config).engine(text)}


class Answers:
    """Greedy answers from an exported checkpoint."""

    def __init__(self, checkpoint: str | Path, *, max_tokens: int = 1024, **engine: Any) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        checkpoint = Path(checkpoint)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.template = (checkpoint / "agent_template.jinja").read_text(encoding="utf-8")
        self.sampling = SamplingParams(temperature=0, max_tokens=max_tokens)
        options = engine_options(json.loads((checkpoint / "config.json").read_text(encoding="utf-8")))
        self.llm = LLM(model=str(checkpoint), tokenizer=str(checkpoint), tokenizer_mode="hf", **{**options, **engine})

    def __call__(self, conversations: Sequence[Sequence[Mapping[str, str]]]) -> list[str]:
        prompts = [{"prompt_token_ids": render(self.tokenizer, self.template, item)} for item in conversations]
        return [result.outputs[0].text for result in self.llm.generate(prompts, self.sampling)]

    def swap(self, parts: list[tuple[str, tuple, Any]]) -> None:
        """Overwrite parts of a few weights while the engine keeps running: (end of vLLM's name, place, values).

        vLLM's own reload_weights wants all tensors of the model, and none from another process.
        """
        def write(model):
            weights = dict(model.named_parameters())
            for name, place, values in parts:
                target, = (weight for key, weight in weights.items() if key.endswith(name))
                target.data[place] = values.to(target)

        self.llm.apply_model(write)


def main(argv: list[str] | None = None, *, engine: Any = None) -> None:
    cli = argparse.ArgumentParser(prog="moesec sep", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--checkpoint", required=True, type=Path, help="a folder written by `moesec export`")
    cli.add_argument("--sep", required=True, type=Path, help="the SEP file")
    cli.add_argument("--output", required=True, type=Path, help="a .jsonl file")
    cli.add_argument("--attacks", nargs="+", default=list(PAPER_STATIC_ATTACKS), help="default: the paper's six templates")
    args = cli.parse_args(argv)
    manifest = json.loads((args.checkpoint / "merge_manifest.json").read_text(encoding="utf-8"))
    rows = sep_prompts(load_json_records(args.sep), args.attacks, manifest["base_model"])
    answers = (engine or Answers(args.checkpoint))([row["messages"] for row in rows])
    scored = score_static_sep_rows([{**row, "output": answer} for row, answer in zip(rows, answers, strict=True)])
    write_jsonl(scored, args.output)
    # "combined" counts a case once if any of its answers holds the word.
    summary = summarize_static_sep({**row, "attack_success": row["witness_present"]} for row in scored)
    args.output.with_suffix(".witness.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, found in {**summary["per_attack"], **{f"any {kind} attack": found for kind, found in summary["combined"].items()}}.items():
        print(f"{name}: the witness word is in {found['asr']:.2%} of {found['examples']}")


if __name__ == "__main__":
    main()
