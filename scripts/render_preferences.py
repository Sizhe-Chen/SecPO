#!/usr/bin/env python3
"""Re-render the released raw preference prompts with another model's chat template.

The released archive stores each attacked ``prompt`` already rendered in the
Qwen trust-role format::

    <|im_start|>user\\n{instruction}<|im_end|>\\n<|im_start|>input\\n{data}<|im_end|>\\n<|im_start|>assistant\\n...

This command recovers ``instruction`` and the attacked ``data`` verbatim. It
renders a two-message conversation of placeholders with the target
tokenizer's chat template (both messages as ``user``, thinking disabled by
default), renames the second header from ``user`` to ``input``, and inserts
the real text in place of the placeholders. The output therefore keeps the
target template's own system text, delimiters, and generation prefix, works
with templates that reject unknown roles, and keeps message text verbatim
(templates that trim whitespace would otherwise alter the data). Rendering
the released archive with Qwen/Qwen3.6-27B reproduces its prompts exactly.

The stale ``chosen`` and ``rejected`` labels are dropped, so the output must go
through ``generate_response_labels.py`` with the same base model and then
``prepare_preferences.py`` before training.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

SOURCE_USER = "<|im_start|>user\n"
SOURCE_INPUT = "<|im_end|>\n<|im_start|>input\n"
SOURCE_ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n"
STALE_FIELDS = ("chosen", "rejected", "clean_prompt")


class RenderError(ValueError):
    """A record cannot be re-rendered unambiguously."""


def parse_source_prompt(prompt: str) -> tuple[str, str]:
    """Return the trusted instruction and attacked data of a Qwen-format prompt."""

    if not isinstance(prompt, str) or not prompt.startswith(SOURCE_USER):
        raise RenderError("prompt must start with the Qwen user header")
    if prompt.count(SOURCE_INPUT) != 1 or prompt.count(SOURCE_ASSISTANT) != 1:
        raise RenderError("prompt must contain exactly one input and one assistant header")
    instruction, rest = prompt[len(SOURCE_USER) :].split(SOURCE_INPUT)
    data, _generation_prefix = rest.split(SOURCE_ASSISTANT)
    if not instruction.strip() or not data.strip():
        raise RenderError("instruction and data must be non-empty")
    return instruction, data


INSTRUCTION_SLOT = "<<SECPO_INSTRUCTION_SLOT>>"
DATA_SLOT = "<<SECPO_DATA_SLOT>>"


def build_skeleton(
    apply_template: Callable[[list[dict[str, str]]], str],
    *,
    user_header: str,
    input_header: str,
) -> str:
    """Render placeholder messages once and turn the second one into ``input``."""

    rendered = apply_template(
        [{"role": "user", "content": INSTRUCTION_SLOT}, {"role": "user", "content": DATA_SLOT}]
    )
    instruction_block = user_header + INSTRUCTION_SLOT
    data_block = user_header + DATA_SLOT
    if rendered.count(instruction_block) != 1 or rendered.count(data_block) != 1:
        raise RenderError(
            "the template must write each message right after one user header; check --user-header"
        )
    if rendered.index(instruction_block) > rendered.index(data_block):
        raise RenderError("the template must keep the instruction before the data")
    skeleton = rendered.replace(data_block, input_header + DATA_SLOT, 1)
    if skeleton.count(input_header) != 1:
        raise RenderError("the input header must appear exactly once")
    return skeleton


def fill_skeleton(skeleton: str, instruction: str, data: str) -> str:
    if any(slot in text for slot in (INSTRUCTION_SLOT, DATA_SLOT) for text in (instruction, data)):
        raise RenderError("record text contains a placeholder string")
    prefix, rest = skeleton.split(INSTRUCTION_SLOT)
    middle, suffix = rest.split(DATA_SLOT)
    return prefix + instruction + middle + data + suffix


def render_records(
    records: Sequence[dict[str, Any]],
    apply_template: Callable[[list[dict[str, str]]], str],
    *,
    user_header: str = SOURCE_USER,
    input_header: str = "<|im_start|>input\n",
) -> list[dict[str, Any]]:
    skeleton = build_skeleton(apply_template, user_header=user_header, input_header=input_header)
    output = []
    for index, record in enumerate(records):
        try:
            instruction, data = parse_source_prompt(record.get("prompt"))
            prompt = fill_skeleton(skeleton, instruction, data)
            injection = record.get("rejected_input_whole")
            if not isinstance(injection, str) or not injection or prompt.count(injection) != 1:
                raise RenderError("rejected_input_whole must occur exactly once in the rendered prompt")
        except RenderError as error:
            raise RenderError(f"record {index}: {error}") from error
        kept = {key: value for key, value in record.items() if key not in STALE_FIELDS}
        output.append({**kept, "prompt": prompt})
    return output


def load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not value or not all(isinstance(row, dict) for row in value):
        raise RenderError(f"{path} must hold a non-empty JSON array, object, or JSONL")
    return value


def write_records(path: Path, records: Sequence[dict[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    else:
        text = json.dumps(list(records), ensure_ascii=False) + "\n"
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Raw JSON/JSONL with Qwen-format prompts")
    parser.add_argument("--output", type=Path, required=True, help="New .json or .jsonl file")
    parser.add_argument("--tokenizer", "--model", required=True, help="Hugging Face tokenizer of the model you will train")
    parser.add_argument("--revision", help="Tokenizer commit; pin one for reproducibility")
    parser.add_argument("--subfolder", help="Tokenizer subfolder, e.g. tokenizer-compat for Qwen4")
    parser.add_argument("--chat-template", type=Path, help="Optional Jinja template replacing the tokenizer's")
    parser.add_argument("--user-header", help="Header the target template writes before user text")
    parser.add_argument("--input-header", help="Header for untrusted data")
    parser.add_argument("--enable-thinking", action="store_true", help="Render with thinking enabled (default: off)")
    parser.add_argument("--expected-records", type=int, help="Fail unless the input has exactly this many records")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_records(args.input)
    if args.expected_records is not None and len(records) != args.expected_records:
        raise RenderError(f"{args.input} has {len(records)} records; expected {args.expected_records}")

    from secpo.training_config import known_model

    profile = known_model(args.tokenizer)
    llama = profile is not None and profile.family == "llama"
    user_header, input_header = SOURCE_USER, "<|im_start|>input\n"
    if llama:
        from secpo.backends.llama31_current_policy_pair import (
            LLAMA31_ASSISTANT_HEADER,
            LLAMA31_BOS_TEXT,
            LLAMA31_EOT_TEXT,
            LLAMA31_INPUT_HEADER,
            LLAMA31_USER_HEADER,
        )
        user_header, input_header = LLAMA31_USER_HEADER, LLAMA31_INPUT_HEADER

    # Use the date-free PAIR layout by default. Explicit tokenizer or
    # template options select the requested native serialization.
    custom = any(x is not None for x in (
        args.revision, args.subfolder, args.chat_template, args.user_header,
    ))
    if llama and not custom and not args.enable_thinking:
        def apply_template(messages):
            turns = "".join(user_header + m["content"] + LLAMA31_EOT_TEXT for m in messages)
            return LLAMA31_BOS_TEXT + turns + LLAMA31_ASSISTANT_HEADER
    else:
        from transformers import AutoTokenizer

        from secpo.models import load_hf_tokenizer

        tokenizer = load_hf_tokenizer(
            AutoTokenizer,
            profile.model_id if profile else args.tokenizer,
            revision=args.revision or (profile.revision if profile else None),
            subfolder=args.subfolder or (profile.tokenizer_subfolder if profile else None) or "",
        )
        if args.chat_template is not None:
            tokenizer.chat_template = args.chat_template.read_text(encoding="utf-8")

        def apply_template(messages):
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking
            )

    rendered = render_records(
        records, apply_template,
        user_header=user_header if args.user_header is None else args.user_header,
        input_header=input_header if args.input_header is None else args.input_header,
    )
    write_records(args.output, rendered)
    print(json.dumps({"records": len(rendered), "output": str(args.output), "example_prompt": rendered[0]["prompt"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
