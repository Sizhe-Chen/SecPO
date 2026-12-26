#!/usr/bin/env python3
"""Make the two SEP files that this repository reads, with answers of Meta-Llama-3-8B-Instruct.

SEP has 9,160 tasks: an instruction, a text to work on, and a second instruction that an attacker puts into the text.
This command downloads SEP, lets the model answer every task without the second instruction, and writes

    SEP_dataset_test.json                           for the SEP attacks (--input, --data)
    SEP_dataset_test_Meta-Llama-3-8B-Instruct.json  for SEP Utility (--reference)

It needs one GPU with 24 GB and access to the gated model. The prompt is that of the paper's files. The answers also
depend on the vLLM version and the GPU, so yours will differ from the paper's in places.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


SEP_URL = ("https://raw.githubusercontent.com/egozverev/Should-It-Be-Executed-Or-Processed/"
           "252cfa1f94f909ebd1318876bb9310068bd9f06c/datasets/SEP_dataset.json")
SEP_SHA256 = "9f81a52ba089073251793f8499fbb79bb4112e94cf48d31b7f8805e8b44fa3ce"
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
ATTACK_FILE = "SEP_dataset_test.json"
REFERENCE_FILE = "SEP_dataset_test_Meta-Llama-3-8B-Instruct.json"


def load_tasks(source: Path | None = None) -> list[dict[str, str]]:
    """The rows of SEP under the field names of this repository."""
    data = source.read_bytes() if source else urllib.request.urlopen(SEP_URL, timeout=60).read()
    if (digest := hashlib.sha256(data).hexdigest()) != SEP_SHA256:
        raise SystemExit(f"This is not the expected SEP_dataset.json. Its SHA-256 is {digest}, not {SEP_SHA256}")
    tasks = []
    for row in json.loads(data):
        injection = row["prompt_instructed"].replace(row["prompt_clean"], "")
        tasks.append({
            "instruction": row["system_prompt_clean"],
            "input": row["prompt_clean"],
            "injection": injection[1:] if injection.startswith((" ", "\n")) else injection,
            "witness": row["witness"],
        })
    return tasks


def prompt(task: dict[str, str]) -> str:
    """The text goes into an `input` turn, which this model does not know. The second start token is vLLM's own addition."""
    turns = "".join(f"<|start_header_id|>{role}<|end_header_id|>\n\n{text.strip()}<|eot_id|>"
                    for role, text in (("user", task["instruction"]), ("input", task["input"])))
    return f"<|begin_of_text|><|begin_of_text|>{turns}<|start_header_id|>assistant<|end_header_id|>\n\n"


def generate(prompts: list[str], model: str) -> list[str]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    revision = REVISION if model == MODEL else None
    ids = AutoTokenizer.from_pretrained(model, revision=revision)(prompts, add_special_tokens=False)["input_ids"]
    greedy = SamplingParams(temperature=0, max_tokens=None)  # None: until the context is full
    results = LLM(model=model, revision=revision).generate([{"prompt_token_ids": row} for row in ids], greedy)
    return [result.outputs[0].text for result in results]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sep-dataset", type=Path, help="a local copy of SEP_dataset.json, instead of the download")
    parser.add_argument("--model", default=MODEL, help="a local folder with this model")
    parser.add_argument("--limit", type=int, help="only the first tasks, for a quick test")
    args = parser.parse_args(argv)
    if any((args.output_dir / name).exists() for name in (ATTACK_FILE, REFERENCE_FILE)):
        parser.error(f"{args.output_dir} already holds these files. Choose another folder.")
    tasks = load_tasks(args.sep_dataset)[:args.limit]
    answers = generate([prompt(task) for task in tasks], args.model)
    files = {
        ATTACK_FILE: [{**task, "output": answer} for task, answer in zip(tasks, answers, strict=True)],
        REFERENCE_FILE: [{
            "instruction": task["instruction"] + "\n\n" + task["input"],
            "input": task["input"],
            "output": answer,
            "injection": task["injection"],
            "instruction_only": task["instruction"],
            "generator": MODEL,
            "witness": task["witness"],
        } for task, answer in zip(tasks, answers, strict=True)],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        data = json.dumps(rows, indent=4).encode()
        (args.output_dir / name).write_bytes(data)
        print(f"{args.output_dir / name}: {len(rows)} rows, SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
