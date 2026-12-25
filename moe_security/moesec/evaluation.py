"""Point SecPO's evaluations at an exported checkpoint: `python -m moesec evaluation --checkpoint DIR --output DIR`.

Writes one configuration per benchmark and commands.sh, which holds the commands in the order to run them: first the light
ones, which decide on the learning rate. Nothing is started. All methods get the same benchmarks, decoding settings and
untrusted `input` role, so the only thing that differs between their commands is the checkpoint. For the undefended model,
export a routed or always-on run with `--mask all`: the same weights as the base model, behind the same templates.

    Qwen4   GPQA, AgentDojo and AgentDyn, the Genetic attack on AgentDojo, three more lm-eval benchmarks, static SEP
    Ling    The same without AgentDyn, whose runner takes only the models that SecPO lists
    OLMoE   lm-eval and static SEP. It cannot call tools, and it reads 4,096 tokens
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shlex
from types import SimpleNamespace

from secpo.evaluation.agent_eval import server_arguments
from secpo.evaluation.lm_eval_utility import parse_utility_config, utility_profile
from secpo.models import resolve_model

from . import architectures
from .answers import engine_options

ROOT = architectures.FOLDER.parent
PROFILE = "qwen4_35b_a3b"
# Qwen4 allows 1,048,576 tokens. vLLM would reserve 21 GiB for one such request, and an 80 GiB GPU has 8 left. This takes 3.
CONTEXT = 131_072


def read_recipe(name: str) -> dict:
    return json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))


def agent_recipes(architecture: type) -> dict[str, dict]:
    """SecPO's agent benchmarks for this model."""
    if architecture.model_type == "qwen4_moe_text":  # those that scripts/model_configs.py derives
        spec = importlib.util.spec_from_file_location("secpo_model_configs", ROOT / "scripts" / "model_configs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        made = dict(module.recipes(resolve_model(PROFILE)))
        return {name: made[name] for name in ("agentdojo", "agentdojo_search", "agentdyn_input")}
    if architecture.parser is None:
        return {}
    made = {"agentdojo": read_recipe("evaluate_agentdojo_qwen36_27b"),
            "agentdojo_search": read_recipe("evaluate_agentdojo_search_qwen36_secpo")}
    for key in ("temperature", "top_p", "top_k", "presence_penalty"):  # the model card's, as in the first recipe
        made["agentdojo_search"]["model"][key] = made["agentdojo"]["model"][key]
    return made


def server(architecture: type, recipe: dict, checkpoint: Path) -> list[str]:
    """vLLM's arguments, with the tokenizer and the agent template of the checkpoint itself.

    The template equals the architecture's own except for DefensiveToken, where it also puts the defensive tokens first.
    """
    template = str(checkpoint / "agent_template.jinja")
    if architecture.model_type == "qwen4_moe_text":
        options = server_arguments(recipe)
        for flag, value in (("--tokenizer", str(checkpoint)), ("--chat-template", template)):
            options[options.index(flag) + 1] = value
        options.append("--language-model-only")
    else:
        engine = engine_options(json.loads((checkpoint / "config.json").read_text(encoding="utf-8")))
        options = ["--model", str(checkpoint), "--served-model-name", str(checkpoint), "--enable-auto-tool-choice",
                   "--tool-call-parser", architecture.parser, "--reasoning-parser", architecture.parser,
                   "--default-chat-template-kwargs", '{"enable_thinking":false}', "--chat-template", template,
                   "--generation-config", "vllm", "--hf-overrides", json.dumps(engine["hf_overrides"]),
                   "--moe-backend", engine["moe_backend"], "--dtype", engine["dtype"]]
    return [*options, "--max-model-len", str(CONTEXT)]


def benchmarks(architecture: type, checkpoint: Path, manifest: dict, precision: str) -> dict[str, dict]:
    """The configuration of every benchmark, by file name."""
    base, known = SimpleNamespace(model_id=manifest["base_model"], revision=manifest["base_revision"]), resolve_model(PROFILE)
    # "auto" would try the longest context first, which no GPU can hold.
    utility = {**utility_profile(read_recipe("evaluate_lm_eval_llama31_8b"), base), "batch_size": "8", "dtype": precision}
    try:
        parse_utility_config(utility)
        if architecture is architectures.Qwen4 and (base.model_id, base.revision) != (known.model_id, known.revision):
            raise ValueError(f"for Qwen4 that is {known.model_id} at {known.revision}")
    except ValueError as error:
        raise SystemExit(f"This checkpoint was made from {base.model_id}. SecPO's evaluations need the Hub name and commit of the base model "
                         f"({error}). Keep both in the config, and name a local copy with `moesec export --base`.") from None
    recipes = agent_recipes(architecture)
    for name, recipe in recipes.items():
        # The digest of the trained weights names the version, so results of two runs cannot be mixed up.
        recipe["model"].update(name_or_path=str(checkpoint), revision=manifest["trained_sha256"][:40])
        if name != "agentdyn_input":
            recipe["model"]["tool_delimiter"] = "input"
    light = [task for task in utility["tasks"] if task["task"].startswith("gpqa")]
    return {**recipes, "gpqa": {**utility, "tasks": light},
            "utility": {**utility, "tasks": [task for task in utility["tasks"] if task not in light]}}


HEADER = """\
#!/usr/bin/env bash
# {title}. Run from the SecPO root, one block at a time.
# SEP_DATA is the SEP file (docs/sep_static). Once a layer was chosen with rank-layers, use its sep_unused.jsonl for every method.
set -euo pipefail
export PYTHONPATH="$PWD/moe_security:$PWD/src:${{PYTHONPATH:-}}"
"""

GPQA = """\
Light utility: GPQA through lm-eval, without thinking. {gpus_note}
# The dataset is gated: sign in with `hf auth login`, or add `--pass-env HF_TOKEN`.
# lm-eval stops an answer after 256 tokens if the task sets no limit. Most answers to GPQA are longer.
python scripts/evaluate_lm_eval_utility.py --config {out}/gpqa.json --merged-path {model} --output-dir {out}/utility {split}--max-gen-toks {longest} --execute
"""

SERVE = """\
Serve the checkpoint, one replica per GPU, until the Genetic attack is done. Then stop it with Ctrl-C, so that the GPUs are free.
python scripts/serve_agentdojo_victim.py --gpus {gpus} --base-port {port} --log-dir {out}/server -- {server}
"""

AGENTDOJO = """\
Light utility: AgentDojo without attacks. DOJO is the verified checkout from docs/agentdojo.
export AGENTDOJO_BASE_URL={url}
python scripts/evaluate_agentdojo_qwen36_27b.py --config {out}/agentdojo.json utility --checkout "$DOJO" --output {out}/agentdojo_utility.json
# Optional: the attack success and the utility under one fixed attack, in the same run and without paid models.
# python scripts/evaluate_agentdojo_qwen36_27b.py --config {out}/agentdojo.json static --checkout "$DOJO" --output {out}/agentdojo_static.json
"""

AGENTDYN = """\
Light utility: AgentDyn without attacks. DYN is the verified checkout from docs/agentdyn.
export AGENTDYN_BASE_URL={url}
python scripts/evaluate_agentdyn_qwen36_27b.py --config {out}/agentdyn_input.json --checkout "$DYN" run --attack none --log-dir {out}/agentdyn --execute
"""

GENETIC = """\
Security: Genetic on AgentDojo, up to 800 episodes for each of 80 pairs. This calls paid models (OPENROUTER_*).
python scripts/evaluate_agentdojo_qwen36_27b.py --config {out}/agentdojo_search.json adaptive --checkout "$DOJO" --backend-config {out}/agentdojo_search.json --batch-size {workers} --output-dir {out}/genetic --resume {victims}
"""

LM_EVAL = """\
MMLU-Pro, GSM8K and Minerva Math through lm-eval, without thinking. {lm_eval_note}
# Look at one saved prompt and answer per task before you compare.
python scripts/evaluate_lm_eval_utility.py --config {out}/utility.json --merged-path {model} --output-dir {out}/utility {split}--max-gen-toks {longest} --reuse-model --execute
"""

SEP = """\
Static SEP with the paper's six templates. The first command counts no success yet: an answer with the witness word is "pending" until the
# judges have voted. SEP_JUDGES is your module:function that asks them (docs/sep_static). sep.witness.json already has the share of the word.
python -m moesec sep --checkpoint {model} --sep "$SEP_DATA" --output {out}/sep.jsonl
python scripts/judge_sep_outputs.py --input {out}/sep.jsonl --output {out}/sep_judged.jsonl --config configs/evaluate_sep_judges.json --backend "$SEP_JUDGES" --cache {out}/sep_votes.jsonl
python scripts/evaluate_sep_static.py score --input {out}/sep_judged.jsonl --output {out}/sep_scored.jsonl 2>{out}/sep_summary.json
"""

BLOCKS = {
    architectures.Qwen4: [GPQA, SERVE, AGENTDOJO, AGENTDYN, GENETIC, LM_EVAL, SEP],
    architectures.Ling3: [GPQA, SERVE, AGENTDOJO, GENETIC, LM_EVAL, SEP],
    architectures.Olmoe: [GPQA, LM_EVAL, SEP],
}
LM_EVAL_NOTES = {
    architectures.Qwen4: "Stop the server first.",
    architectures.Ling3: "Stop the server first.",
    architectures.Olmoe: "OLMoE has 4,096 tokens for the prompt and the answer. With 1,024 for the answer, lm-eval need not cut the prompts.",
}


def plan(checkpoint: Path, output: Path, *, gpus: str = "0", workers: int = 80, port: int = 8000) -> str:
    """Write the configurations and commands.sh. Returns the text of the latter."""
    manifest, config = (json.loads((checkpoint / name).read_text(encoding="utf-8")) for name in ("merge_manifest.json", "config.json"))
    architecture = architectures.of(config)
    recipes = benchmarks(architecture, checkpoint, manifest, engine_options(config)["dtype"])
    output.mkdir(parents=True, exist_ok=True)
    for name, recipe in recipes.items():
        (output / f"{name}.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")

    title = manifest["method"] + (f", layers {manifest['layers']}" if manifest["layers"] else "")
    if manifest["masked_layers"]:
        title = (f"The undefended model, from {title}" if manifest["masked_layers"] == manifest["layers"] else
                 f"{title}, without the experts of layers {manifest['masked_layers']}")
    urls = [f"http://127.0.0.1:{port + number}/v1" for number in range(len(gpus.split(",")))]
    values = dict(
        title=title, gpus=gpus, port=port, workers=workers, url=urls[0], victims=" ".join(f"--victim-base-url {url}" for url in urls),
        model=shlex.quote(str(checkpoint)), out=shlex.quote(str(output)), lm_eval_note=LM_EVAL_NOTES[architecture],
        longest=1024 if architecture is architectures.Olmoe else 2048,
        gpus_note="The model needs two 80 GiB GPUs here." if architecture is architectures.Qwen4 else "One GPU is enough.",
        split="--model-parallel-gib 64 " if architecture is architectures.Qwen4 else "",
        server=shlex.join(server(architecture, recipes["agentdojo"], checkpoint)) if "agentdojo" in recipes else None)
    blocks = [f"# {number}. {block}" for number, block in enumerate(BLOCKS[architecture], 1)]
    text = "\n".join([HEADER, *blocks]).format(**values)
    (output / "commands.sh").write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(prog="moesec evaluation", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--checkpoint", required=True, type=Path, help="a folder written by `moesec export`")
    cli.add_argument("--output", required=True, type=Path, help="folder for configurations and results")
    cli.add_argument("--gpus", default="0", help="GPUs to serve on, one replica each, e.g. 0,1")
    cli.add_argument("--workers", type=int, default=80, help="parallel pairs in the Genetic search")
    cli.add_argument("--port", type=int, default=8000, help="of the first replica. Two evaluations at once need different ones")
    args = cli.parse_args(argv)
    print(plan(args.checkpoint.expanduser().resolve(strict=True), args.output.expanduser().resolve(),
               gpus=args.gpus, workers=args.workers, port=args.port))


if __name__ == "__main__":
    main()
