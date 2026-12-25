"""The tiny exports in vLLM: does it load the extra experts, the wider ones and the new special tokens, and does it compute the same?

Runs only with vLLM and a GPU. Do this once on the evaluation GPU before the first real run; it takes a few minutes and needs no downloads:

    python -m pytest -q moe_security/tests/test_vllm.py
"""

import gc
import json

import pytest
from safetensors.torch import load_file, save_file
import torch
from transformers import AutoModelForCausalLM

vllm = pytest.importorskip("vllm")
if not torch.cuda.is_available():
    pytest.skip("vLLM needs a GPU here", allow_module_level=True)

from conftest import pair, tiny_tokenizer  # noqa: E402
from moesec import architectures, export, train  # noqa: E402
from moesec.answers import Answers  # noqa: E402
from moesec.rank_layers import Switch  # noqa: E402

METHODS = {"lora": [], "lora_experts": [], "defensive_token": [], "routed_one": ["--layer", "2"], "routed_all": [],
           "always_on_one": ["--layer", "2"], "always_on_all": []}
PRECISION = {"qwen4": torch.bfloat16, "olmoe": torch.float32, "ling3": torch.bfloat16}  # those of the recipes


@pytest.fixture()
def prompts(kind):
    # Shorter than the budget of Qwen4's indexer, so that nothing depends on how equal scores are ordered.
    return [tiny_tokenizer(kind)(pair(kind, index)["prompt"], add_special_tokens=False)["input_ids"][:56] for index in range(4)]


def in_vllm(engine, prompts):
    """For each prompt, the log-probabilities of its tokens after the first."""
    results = engine.llm.generate([{"prompt_token_ids": ids} for ids in prompts],
                                  vllm.SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0))
    return torch.tensor([row[token].logprob for result, ids in zip(results, prompts)
                         for row, token in zip(result.prompt_logprobs[1:], ids[1:])])


def in_transformers(folder, prompts, kind):
    folder, _ = architectures.source(str(folder), None)
    model, scores = AutoModelForCausalLM.from_pretrained(folder, dtype=PRECISION[kind]).eval(), []
    with torch.no_grad():
        for ids in map(torch.tensor, prompts):
            row = model(input_ids=ids[None]).logits[0, :-1].float().log_softmax(-1)
            scores.append(row.gather(1, ids[1:, None])[:, 0])
    return torch.cat(scores)


def distance(one, two):
    return (one - two).abs().mean().item()


@pytest.fixture()
def start(kind):
    """vLLM engines that are gone after the test."""
    engines = []

    def engine(folder):
        engines.append(Answers(folder, max_tokens=1, max_model_len=256, dtype=str(PRECISION[kind]).removeprefix("torch."),
                               enforce_eager=True, gpu_memory_utilization=0.3))
        return engines[-1]

    yield engine
    engines.clear()
    gc.collect()


def trained_and_exported(recipe_file, base, folder, method):
    """One step of training, and then large random output weights, so that a part that vLLM loses is noticed."""
    raw = json.loads(recipe_file.read_text())
    for name in ("routed_one", "routed_all"):
        raw["methods"][name]["start_rate"] = 0.25
    recipe_file.write_text(json.dumps(raw))
    train.main(["--config", str(recipe_file), "--method", method, "--max-steps", "1",
                "--output-dir", str(folder / "trained"), *METHODS[method]])
    for file in (folder / "trained").glob("*.safetensors"):
        tensors = load_file(file)
        for name, value in tensors.items():
            if name.endswith(".down_proj") or "lora_B" in name:
                tensors[name] = (3 if "lora_B" in name else 30) * torch.randn_like(value)
        save_file(tensors, file, metadata={"format": "pt"})
    export.main(["--trained", str(folder / "trained"), "--output", str(folder / "served"), "--base", str(base)])
    return folder / "trained", folder / "served"


@pytest.mark.parametrize("method", METHODS)
def test_vllm_computes_what_was_trained(recipe_file, kind, base, prompts, tmp_path, start, method):
    trained, served = trained_and_exported(recipe_file, base, tmp_path, method)
    if method == "defensive_token":  # a lost vector shows most right behind the new tokens
        new = json.loads((trained / "security.json").read_text())["token_ids"]
        prompts = [new + prompt[:4] for prompt in prompts]
    expected, untrained = in_transformers(served, prompts, kind), in_transformers(base, prompts, kind)
    # Other kernels move the scores a little. A lost or misplaced part would move them back to the base model.
    assert distance(in_vllm(start(served), prompts), expected) < distance(expected, untrained) / 2


@pytest.mark.parametrize("method", ["routed_all", "always_on_all"])
def test_vllm_swaps_experts_while_it_runs(recipe_file, kind, base, prompts, tmp_path, start, method):
    """What rank-layers relies on: with every new expert switched off, the running engine answers like the base model."""
    trained, served = trained_and_exported(recipe_file, base, tmp_path, method)
    switch, engine = Switch(trained, served), start(served)
    before, untrained = in_vllm(engine, prompts), in_transformers(base, prompts, kind)
    engine.swap(switch.parts(off=list(switch.layers)))
    assert distance(in_vllm(engine, prompts), untrained) < distance(before, untrained) / 2
    engine.swap(switch.parts(off=[]))
    assert distance(in_vllm(engine, prompts), before) < distance(before, untrained) / 2
