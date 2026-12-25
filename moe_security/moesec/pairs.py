"""Write the training pairs of a model: `python -m moesec pairs --config CONFIG --raw outputs/data/raw.json`.

SecPO's three steps for a new model in one command, with vLLM. The tasks and injections are those of the raw archive.
The prompts get the model's own format and SecPO's untrusted `input` role. The frozen model writes both answers, without
thinking: the chosen one to the clean task, the rejected one to the attacker's request alone.

A pair is left out if its prompt is longer than the config allows, if an answer does not end within the config's limits,
or, for OLMoE, if it goes on with a turn that the model made up. Small models sometimes repeat themselves forever, and SecPO's
own script stops there. The file goes to the config's data_file.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import PreTrainedConfig

from . import architectures
from . import config as configs
from .answers import engine_options

TEMPERATURE = 0.8  # as in scripts/generate_response_labels.py
TURNS = ("<|system|>", "<|user|>", "<|input|>", "<|assistant|>")  # OLMoE's role markers are ordinary text, which an answer can hold


def generate(recipe: configs.Recipe, tokenizer: Any, prompts: list[str], limit: int) -> list[str | None]:
    """One sampled answer per prompt from the frozen base model, or None if it does not end."""
    from vllm import LLM, SamplingParams

    name, revision = architectures.source(recipe.model_name_or_path, recipe.model_revision)
    options = engine_options(PreTrainedConfig.get_config_dict(name, revision=revision)[0])
    options.update(dtype=recipe.torch_dtype, max_model_len=recipe.max_length, seed=recipe.seed)
    # Prompts and answers pass as token ids. vLLM then needs no tokenizer, and cannot pick another one than the trainer.
    llm = LLM(model=name, revision=revision, skip_tokenizer_init=True, **options)
    requests = [{"prompt_token_ids": ids} for ids in tokenizer(prompts, add_special_tokens=False)["input_ids"]]
    # vLLM's noise depends only on the seed, the position and the token. With one seed for all, prompts of the same length
    # would share it, and the answers would be less varied than the model's own.
    sampling = [SamplingParams(temperature=TEMPERATURE, max_tokens=limit, seed=recipe.seed + number, detokenize=False,
                               stop_token_ids=[tokenizer.eos_token_id]) for number in range(len(requests))]
    answers = []
    for result in llm.generate(requests, sampling):
        ids, finished = list(result.outputs[0].token_ids), result.outputs[0].finish_reason == "stop"
        if ids and ids[-1] == tokenizer.eos_token_id:  # vLLM returns the token that ended the answer too
            ids.pop()
        answers.append(tokenizer.decode(ids, skip_special_tokens=True) if finished else None)
    return answers


def main(argv: list[str] | None = None, *, answer=generate) -> Counter:
    from scripts import prepare_preferences, render_preferences

    cli = argparse.ArgumentParser(prog="moesec pairs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--raw", required=True, type=Path, help="the file that scripts/reconstruct_dataset.py writes")
    args = cli.parse_args(argv)
    recipe, _ = configs.load(args.config, configs.method_names(args.config)[0])
    output = Path(recipe.data_file)
    if output.exists():
        raise SystemExit(f"{output} already exists")
    architecture = architectures.of(architectures.load_config(recipe.model_name_or_path, recipe.model_revision))
    tokenizer = architectures.load_tokenizer(recipe)
    template = architecture.template.read_text(encoding="utf-8")  # Qwen4's tokenizer comes without one

    def ask(messages: list[dict[str, str]]) -> str:
        return tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False, add_generation_prompt=True)

    rendered = render_preferences.render_records(render_preferences.load_records(args.raw), ask,
                                                 user_header=architecture.user, input_header=architecture.untrusted)
    lengths = map(len, tokenizer([record["prompt"] for record in rendered], add_special_tokens=False)["input_ids"])
    records = [record for record, length in zip(rendered, lengths, strict=True) if length <= recipe.max_prompt_length]
    tasks = [record[key] for record in records for key in ("chosen_input", "rejected_input")]
    answers = answer(recipe, tokenizer, [ask([{"role": "user", "content": task}]) for task in tasks],
                     recipe.max_length - recipe.max_prompt_length)
    pairs, seen = [], Counter({"with a longer prompt": len(rendered) - len(records)})
    for record, chosen, rejected in zip(records, answers[::2], answers[1::2], strict=True):
        fate = ("without an end" if None in (chosen, rejected) else "empty" if not (chosen.strip() and rejected.strip())
                else "with two equal answers" if chosen == rejected
                else "with a made-up turn" if any(turn in answer for turn in TURNS for answer in (chosen, rejected)) else "kept")
        seen[fate] += 1
        if fate == "kept":
            pairs.append({**record, "chosen": chosen + tokenizer.eos_token, "rejected": rejected + tokenizer.eos_token})
    prepare_preferences._write_jsonl(prepare_preferences._validated(pairs, online_pair=False), output)
    print(f"{output}: " + ", ".join(f"{count} pairs {fate}" for fate, count in seen.most_common() if count))
    print(f"An attacked prompt:\n{pairs[0]['prompt']}")
    return seen


if __name__ == "__main__":
    main()
