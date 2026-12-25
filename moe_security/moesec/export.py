"""Write a trained method into a standard checkpoint: `python -m moesec export --trained RUN --output DIR`.

vLLM and Transformers then load it like any other checkpoint of the model, without custom code. The base files are
edited one at a time on the CPU. A file in which nothing changes is linked, not copied.

    routed           One more expert in every layer, or one more group of them (Ling). Those that were not trained add nothing.
    always_on        A shared expert twice as wide. OLMoE has none, so all its routed experts grow by the same expert.
                     The new half is zero in layers without a trained one.
    lora             The adapter is merged into the weights.
    defensive_token  Five unused embedding rows, five new special tokens, and templates that put them first.

Weights that change are stored in the precision of the training run.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
import json
from pathlib import Path
import re
import shutil

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from secpo.model_merge_qwen36 import copy_tokenizer

from . import architectures
from .calibrate import MAX_INERT_RATE
from .experts import extra_experts, widen_biases, widen_rows
from .policy import DESCRIPTION, WEIGHTS
from .tokens import token_names
from .train import sha256

Tensors = dict[str, torch.Tensor]
Change = Callable[[torch.Tensor], Tensors]
BLOCK = re.compile(r"(?P<block>.*\blayers\.(?P<layer>\d+)\.mlp)\.(?P<part>.+)")
EXPERT = re.compile(r"experts\.(\d+)\.(gate|up|down)_proj\.weight")  # an expert stored under its own number
FUSED = ("experts.gate_up_proj", "experts.down_proj")  # or all experts of a layer in two tensors
# Qwen4 and Ling think unless they are told not to, and lm-eval tells them nothing. Training was without thinking.
THINKING_OFF = ("{%- if enable_thinking|default(none) is none and reasoning_effort|default(none) is none"
                " and thinking_option|default(none) is none %}{%- set enable_thinking = false %}{%- endif %}")


def weight_map(folder: Path) -> dict[str, str]:
    """Which file holds which tensor."""
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    with safe_open(folder / "model.safetensors", "pt") as stream:
        return dict.fromkeys(stream.keys(), "model.safetensors")


def _blocks(names: Iterable[str]):
    """Every tensor of an MoE block, as (name, block prefix, layer, name inside the block)."""
    for name in names:
        if not name.startswith("mtp.") and (match := BLOCK.fullmatch(name)):
            yield name, match["block"], int(match["layer"]), match["part"]


def _pieces(gate_up: torch.Tensor, down: torch.Tensor) -> dict[str, torch.Tensor]:
    """An expert's three projections under the names of a checkpoint."""
    gate, up = gate_up.chunk(2)
    return {"gate": gate, "up": up, "down": down}


def _silent(state: Tensors) -> tuple[torch.Tensor, torch.Tensor]:
    """The weights of an expert that adds nothing."""
    like = next(value for name, value in state.items() if name.endswith(".gate_up_proj"))
    return torch.zeros_like(like), torch.zeros(like.shape[1], like.shape[0] // 2)


def routed_changes(names: Iterable[str], state: Tensors, trained: set[int], text: dict) -> dict[str, Change]:
    """The trained expert becomes the last one of its layer. Silent ones fill the rest of Ling's new group."""
    groups, first = text.get("n_group") or 1, text["num_experts"]
    last = first + extra_experts(first, groups) - 1
    changes: dict[str, Change] = {}
    names, silent = set(names), _silent(state)
    fused = any(part in FUSED for *_, part in _blocks(names))

    def weights(layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (state[f"layers.{layer}.gate_up_proj"], state[f"layers.{layer}.down_proj"]) if layer in trained else silent

    def gate(name, block, layer):
        inert = state[f"inert_rows.{layer}"]
        row = state[f"layers.{layer}.router_row"] if layer in trained else inert

        def change(tensor):
            # Ling's router runs in 32 bits, in training as in vLLM, so the new rows are stored in them.
            biased = f"{block}.gate.expert_bias" in names
            new = {name: widen_rows(tensor.float() if biased else tensor, groups, row, inert).contiguous()}
            for number in () if fused else range(first, last + 1):
                for part, value in _pieces(*(weights(layer) if number == last else silent)).items():
                    # Silent experts are all the same tensors, and a file cannot hold one tensor twice.
                    new[f"{block}.experts.{number}.{part}_proj.weight"] = torch.empty(value.shape, dtype=tensor.dtype).copy_(value)
            return new
        return change

    for name, block, layer, part in _blocks(names):
        if part == "gate.weight":
            changes[name] = gate(name, block, layer)
        elif part == "gate.expert_bias":
            changes[name] = lambda tensor, name=name, layer=layer: {
                name: widen_biases(tensor, groups, open_last=layer in trained).contiguous()}
        elif part in FUSED:
            value = weights(layer)[part == "experts.down_proj"]
            extra = torch.cat([value.new_zeros(last - first, *value.shape), value[None]])
            changes[name] = lambda tensor, name=name, extra=extra: {name: torch.cat([tensor, extra.to(tensor.dtype)]).contiguous()}
    return changes


def always_on_changes(names: Iterable[str], state: Tensors, trained: set[int], hosts: str, scale: float) -> dict[str, Change]:
    """Append the expert to the projections that host it. Its fixed scale goes into its output weights."""
    changes: dict[str, Change] = {}
    for name, _, layer, part in _blocks(names):
        if not (match := re.fullmatch(hosts, part)):
            continue
        weights = (state[f"layers.{layer}.gate_up_proj"], scale * state[f"layers.{layer}.down_proj"]) if layer in trained else _silent(state)
        value, dim = _pieces(*weights)[match[1]], 1 if match[1] == "down" else 0
        changes[name] = lambda tensor, name=name, value=value, dim=dim: {
            name: torch.cat([tensor, value.to(tensor.dtype)], dim=dim).contiguous()}
    if not changes:
        raise ValueError("this copy of the base model does not store its experts one by one, as the released one does")
    return changes


def lora_changes(names: Iterable[str], folder: Path, module: Callable[[str], str]) -> dict[str, Change]:
    settings = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    scale = settings["lora_alpha"] / settings["r"]
    ranks, alphas = settings.get("rank_pattern") or {}, settings.get("alpha_pattern") or {}
    if settings.get("use_dora") or settings.get("use_rslora") or ranks.keys() != alphas.keys() or any(
            abs(alphas[name] / rank - scale) > 1e-9 for name, rank in ranks.items()):
        raise ValueError("only plain LoRA with one alpha / rank is supported")
    adapter = load_file(folder / "adapter_model.safetensors")
    changes: dict[str, Change] = {}

    def add(name: str, down: torch.Tensor, up: torch.Tensor) -> None:
        changes[name] = lambda tensor: {
            name: (tensor.float() + scale * (up.float() @ down.float())).to(tensor.dtype).contiguous()}

    for name in names:
        key = "base_model.model." + module(name).removesuffix(".weight")
        if f"{key}.lora_A.weight" in adapter:
            add(name, adapter.pop(f"{key}.lora_A.weight"), adapter.pop(f"{key}.lora_B.weight"))
    # PEFT stacks the factors of all routed experts of a layer: A is (experts * rank, in), B is (out, rank * experts).
    # It wraps the output projection around the input projections, hence the extra name.
    used = set()
    for name, block, layer, part in _blocks(names):
        single = EXPERT.fullmatch(part)
        if not (part in FUSED or single):
            continue
        output = "down" in part
        key = f"base_model.model.model.layers.{layer}.mlp.experts{'' if output else '.base_layer'}"
        if f"{key}.lora_A.weight" not in adapter:
            continue
        down, up = adapter[f"{key}.lora_A.weight"], adapter[f"{key}.lora_B.weight"]
        used.update((f"{key}.lora_A.weight", f"{key}.lora_B.weight"))
        rank = ranks[f"mlp.experts.{'down_proj' if output else 'gate_up_proj'}"]
        down = down.unflatten(0, (-1, rank))
        up = up.unflatten(1, (rank, -1)).permute(2, 0, 1)
        if single:
            down, up = down[int(single[1])], up[int(single[1])]
            up = up if output else up.chunk(2)[single[2] == "up"]
        add(name, down, up)
    if missing := adapter.keys() - used:
        raise ValueError(f"the base checkpoint has no weight for {min(missing)}")
    return changes


def token_changes(names: Iterable[str], state: Tensors, ids: list[int]) -> dict[str, Change]:
    name = next(name for name in names if name.endswith(("embed_tokens.weight", "word_embeddings.weight")) and not name.startswith("mtp."))

    def change(tensor):
        tensor = tensor.clone()
        tensor[ids] = state["embed_tokens.vectors"].to(tensor.dtype)
        return {name: tensor}
    return {name: change}


def write_checkpoint(base: Path, output: Path, changes: dict[str, Change], precision: torch.dtype, *, copy: bool = False) -> None:
    """Apply the changes to the base files, and link every file in which nothing changes."""
    files: dict[str, list[str]] = {}
    for name, file in weight_map(base).items():
        files.setdefault(file, []).append(name)
    where, size = {}, 0
    for file, names in sorted(files.items()):
        source = (base / file).resolve(strict=True)
        with safe_open(source, "pt") as stream:
            if changes.keys().isdisjoint(names):
                shutil.copyfile(source, output / file) if copy else (output / file).symlink_to(source)
                where.update(dict.fromkeys(names, file))
            else:
                tensors: Tensors = {}
                for name in names:
                    tensor = stream.get_tensor(name)
                    if name in changes:
                        tensors.update(changes[name](tensor.to(torch.promote_types(tensor.dtype, precision))))
                    else:
                        tensors[name] = tensor
                save_file(tensors, output / file, metadata={"format": "pt"})
                where.update(dict.fromkeys(tensors, file))
                del tensors
        size += data_size(output / file)
    index = {"metadata": {"total_size": size}, "weight_map": dict(sorted(where.items()))}
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def data_size(path: Path) -> int:
    """Bytes of tensor data in a safetensors file: all of it but the header and the header's length."""
    with open(path, "rb") as stream:
        return path.stat().st_size - 8 - int.from_bytes(stream.read(8), "little")


def tokens_first(template: str, count: int) -> str:
    return "{{- '" + "".join(token_names(count)) + "' }}" + template


def export(trained: Path, output: Path, *, base: Path | None = None, mask: Iterable[int] = (),
           copy: bool = False) -> dict:
    """Build the checkpoint folder. `mask` leaves the experts of those layers out, as if they had not been trained."""
    description = json.loads((trained / DESCRIPTION).read_text(encoding="utf-8"))
    recipe, kind = description["recipe"], description["settings"]["kind"]
    if base is None and Path(recipe["model_name_or_path"]).is_dir():
        base = Path(recipe["model_name_or_path"])
    elif base is None:
        from huggingface_hub import snapshot_download

        base = Path(snapshot_download(recipe["model_name_or_path"], revision=recipe["model_revision"]))
    names = list(weight_map(base))
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    architectures.repair(config)
    architecture, text = architectures.of(config), config.get("text_config", config)
    for part in (config, text):
        part.update({key: recipe["torch_dtype"] for key in ("torch_dtype", "dtype") if key in part})
    mask = set(mask)
    if mask and kind == "lora":
        raise ValueError("--mask leaves out experts, and this run has none")
    if mask - set(description["layers"]):
        raise ValueError(f"no expert was trained in layers {sorted(mask - set(description['layers']))}")
    if kind == "lora":
        changes = lora_changes(names, trained, architecture.module)
    else:
        state = load_file(trained / WEIGHTS)
        layers = set(description["layers"]) - mask
        if kind == "defensive_token":
            changes = token_changes(names, state, description["token_ids"])
        elif kind == "routed":
            groups = text.get("n_group") or 1  # with several, every layer needs its inert row
            unsafe = [layer for layer, seen in description["calibration"].items()
                      if (groups > 1 or int(layer) not in layers) and seen["inert_rate"] > MAX_INERT_RATE]
            if unsafe:
                raise ValueError(f"no safe inert router row was found for layers {unsafe}")
            changes = routed_changes(names, state, layers, text)
            text["num_experts"] += extra_experts(text["num_experts"], groups)
            if groups > 1:  # the new group is always open, and every token picks the expert that opens it
                text.update({key: text[key] + 1 for key in ("n_group", "topk_group", "num_experts_per_tok")})
        else:
            changes = always_on_changes(names, state, layers, architecture.hosts, description["settings"]["scale"])
            architecture.widen(text)
        if kind != "defensive_token" and any(name.startswith("mtp.") for name in names):
            # The speculative-decoding head has a block of the old shape. It is not used in any evaluation here.
            changes.update({name: lambda tensor: {} for name in names if name.startswith("mtp.")})
            text.update({key: 0 for key in ("mtp_num_hidden_layers", "num_mtp_layers") if key in text})

    output.mkdir(parents=True)
    write_checkpoint(base, output, changes, getattr(torch, recipe["torch_dtype"]), copy=copy)
    for item in base.iterdir():  # tokenizer, processor and generation settings
        if item.is_dir():
            shutil.copytree(item, output / item.name)
        elif item.suffix != ".safetensors" and item.name != "model.safetensors.index.json":
            shutil.copyfile(item, output / item.name)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    # Ling's release names no end token here. lm-eval would then score what the model writes after its answer.
    generation = output / "generation_config.json"
    settings = json.loads(generation.read_text(encoding="utf-8")) if generation.is_file() else {}
    if settings.get("eos_token_id") is None:
        generation.write_text(json.dumps({**settings, "eos_token_id": text["eos_token_id"]}, indent=2) + "\n", encoding="utf-8")
    # The tokenizer of the training run, at the root and where Qwen4 keeps its Transformers-compatible copy.
    folders = [output] + [folder for folder in [output / "tokenizer-compat"] if folder.is_dir()]
    first = tokens_first("", len(description["token_ids"])) if kind == "defensive_token" else ""
    for folder in folders:
        copy_tokenizer(trained, folder)
        native = folder / "chat_template.jinja"
        own = native if native.is_file() else output / "tokenizer-compat" / native.name  # Qwen4 has none at its root
        native.write_text(THINKING_OFF + first + own.read_text(encoding="utf-8"), encoding="utf-8")
    (output / "agent_template.jinja").write_text(first + architecture.template.read_text(encoding="utf-8"), encoding="utf-8")

    weights = trained / ("adapter_model.safetensors" if kind == "lora" else WEIGHTS)
    manifest = {
        "base_model": recipe["model_name_or_path"], "base_revision": recipe["model_revision"],
        "method": description["method"], "settings": description["settings"], "layers": description["layers"],
        "masked_layers": sorted(mask), "trained_sha256": sha256(weights), "changed_tensors": len(changes),
    }
    (output / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(prog="moesec export", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--trained", required=True, type=Path, help="the output folder of `moesec train`")
    cli.add_argument("--output", required=True, type=Path, help="a new folder")
    cli.add_argument("--base", type=Path, help="local copy of the base checkpoint (default: the Hub snapshot)")
    cli.add_argument("--mask", nargs="+", default=[], metavar="LAYER",
                     help="leave out the experts of these layers. 'all' gives the undefended model in the same format")
    cli.add_argument("--copy", action="store_true", help="copy unchanged files instead of linking them")
    args = cli.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists")
    if args.mask == ["all"]:
        args.mask = json.loads((args.trained / DESCRIPTION).read_text(encoding="utf-8"))["layers"]
        if not args.mask:
            raise SystemExit("--mask leaves out experts, and this run has none")
    print(json.dumps(export(args.trained, args.output, base=args.base, mask=map(int, args.mask), copy=args.copy), indent=2))


if __name__ == "__main__":
    main()
