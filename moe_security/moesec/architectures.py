"""What differs between the three models. The rest of this package is written against the classes here.

A class names the router's surroundings in a mixture-of-experts (MoE) block, the weights that LoRA has to reach, the
prompt format and how the checkpoint stores all this. The routers themselves need no description: `experts.route` runs
the model's own code. To support another model, add a class to ARCHITECTURES and a file to configs/.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from itertools import chain
import json
from pathlib import Path
import tempfile
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedConfig

from secpo.training_cli import _load_tokenizer

FOLDER = Path(__file__).resolve().parents[1]
LORA_EXPERTS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")  # the routed experts, optional


class Olmoe:
    """OLMoE-1B-7B: 64 experts in each of 16 layers. A token's output is the sum of eight of them and nothing else."""

    model_type = "olmoe"
    lora_targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    user, untrusted = "<|user|>\n", "<|input|>\n"  # the headers of a training prompt
    template = FOLDER / "templates" / "olmoe_input_role.jinja"
    parser: str | None = None  # vLLM's name for the format of tool calls. OLMoE makes none.
    # The projections of the checkpoint that an always-on expert is appended to, and where vLLM keeps the last of them.
    hosts = r"experts\.\d+\.(gate|up|down)_proj\.weight"
    vllm_host = "experts.routed_experts.w2_weight"

    @staticmethod
    def beside(block, x: torch.Tensor):
        """What the block adds to its routed experts."""
        return 0

    @staticmethod
    def opening(block, x: torch.Tensor):
        """How strongly the always-on expert counts for each token.

        OLMoE has no expert that every token uses. But if all 64 contain the same extra expert, every token gets it with
        the sum of its eight routing weights. That is a standard checkpoint, with experts twice as wide.
        """
        return block.gate(x)[1].sum(dim=-1, keepdim=True)

    @staticmethod
    def widen(config: dict) -> None:
        """Tell the checkpoint's config about the always-on expert."""
        config["intermediate_size"] *= 2

    @staticmethod
    def module(name: str) -> str:
        """The module of the loaded model that a tensor of the checkpoint belongs to."""
        return name

    @staticmethod
    def engine(config: dict) -> dict[str, Any]:
        """What vLLM has to be told beyond the checkpoint."""
        # On Blackwell GPUs, vLLM's default kernel takes no FP32 experts.
        return {"moe_backend": "triton"}


class Qwen4(Olmoe):
    """Qwen4-35B-A3B: 256 routed experts per layer, and a shared expert behind a gate of its own."""

    model_type = "qwen4_moe_text"
    # 30 of the 40 attention layers are linear, and name their projections differently from the 10 with ordinary queries,
    # keys and values. A list without the first three names trains a quarter of the attention layers.
    lora_targets = ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj")  # the last three are the shared expert's
    user, untrusted = "<|im_start|>user\n", "<|im_start|>input\n"
    template = FOLDER.parent / "templates" / "qwen4_agent_input_role.jinja"
    parser = "qwen4"
    hosts = r"shared_expert\.(gate|up|down)_proj\.weight"
    vllm_host = "shared_expert.down_proj.weight"

    @staticmethod
    def beside(block, x):
        return torch.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)

    @staticmethod
    def opening(block, x):
        """A second shared expert shares the gate of the first. The checkpoint gets a shared expert twice as wide."""
        return torch.sigmoid(block.shared_expert_gate(x))

    @staticmethod
    def widen(config):
        config["shared_expert_intermediate_size"] += config["moe_intermediate_size"]

    @staticmethod
    def module(name):
        return name.replace("model.language_model.", "model.")

    @staticmethod
    def engine(config):
        return {"language_model_only": True}


class Ling3(Olmoe):
    """Ling-3.0-tiny: 128 routed experts and a shared one in 23 of 24 layers. The first layer has an ordinary MLP.

    Its router ranks 8 groups of 16 experts, keeps the best four groups and picks eight experts among them. A new expert
    gets a ninth group, so that it does not disturb the ranking of the others. See `experts.extra_experts`.
    """

    model_type = "bailing_hybrid"
    # Linear attention: queries, keys, values, output gate and output. Every fourth layer compresses them (q_a to kv_b).
    lora_targets = ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa",
                    "kv_b_proj", "gate_proj", "up_proj", "down_proj")  # the last three: shared experts and the first MLP
    user, untrusted = "<role>HUMAN</role>", "<role>INPUT</role>"
    template = FOLDER / "templates" / "ling3_agent_input_role.jinja"
    parser = "ling3"
    hosts = r"shared_experts\.(gate|up|down)_proj\.weight"
    vllm_host = "shared_experts.down_proj.weight"

    @staticmethod
    def beside(block, x):
        return block.shared_experts(x)

    @staticmethod
    def opening(block, x):
        """Nothing gates Ling's shared expert. The checkpoint gets a second one."""
        return 1

    @staticmethod
    def widen(config):
        config["num_shared_experts"] += 1

    @staticmethod
    def module(name):
        return name.replace(".attention.dense.", ".self_attn.o_proj.").replace(".attention.", ".self_attn.")

    @staticmethod
    def engine(config):
        # Transformers reads `head_dim` as the size of the linear attention and then reuses the name for another one.
        # vLLM's Ling wants the first. The alternative is --trust-remote-code, which runs the model repository's code.
        # On Blackwell GPUs, vLLM's default kernel takes at most 8 picks and 4 open groups. A ninth group needs 9 and 5.
        return {"hf_overrides": {"head_dim": config["head_dim"]}, "moe_backend": "triton"}


ARCHITECTURES = {kind.model_type: kind for kind in (Qwen4, Olmoe, Ling3)}


def of(config: PreTrainedConfig | dict) -> type[Olmoe]:
    """The class for a loaded config, or for the contents of a config.json."""
    kind = config.get("text_config", config)["model_type"] if isinstance(config, dict) else config.get_text_config().model_type
    if kind not in ARCHITECTURES:
        raise ValueError(f"no support for {kind}. Known: {', '.join(ARCHITECTURES)}")
    return ARCHITECTURES[kind]


def moe_layers(model: torch.nn.Module) -> list[int]:
    """The decoder layers with an MoE block, whether or not an expert was added to it."""
    return [index for index, layer in enumerate(model.model.layers)
            if hasattr(getattr(layer.mlp, "block", layer.mlp), "experts")]


# Loading

def repair(config: dict) -> bool:
    """Correct what Transformers refuses in a released config.json. Says whether there was something to correct."""
    bound = config.get("kda_lower_bound")
    if type(bound) is not int:  # Ling-3.0-tiny says -5. Transformers 5.27.1 wants -5.0, even to load the tokenizer.
        return False
    config["kda_lower_bound"] = float(bound)
    return True


_copies: list[tempfile.TemporaryDirectory] = []  # deleted when the program ends


@cache
def source(name: str, revision: str | None) -> tuple[str, str | None]:
    """Where to load a base model from: its own name, or a linked copy with a repaired config.json."""
    if not repair(dict(PreTrainedConfig.get_config_dict(name, revision=revision)[0])):
        return name, revision
    folder = Path(name)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(name, revision=revision))
    _copies.append(tempfile.TemporaryDirectory(prefix="moesec-"))
    linked = Path(_copies[-1].name)
    for item in folder.iterdir():
        if item.name != "config.json":
            (linked / item.name).symlink_to(item.resolve())
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    repair(config)
    (linked / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(linked), None


def load_config(name: str, revision: str | None = None) -> PreTrainedConfig:
    """The language model's part of the config, for an architecture that is supported. Reads only config.json."""
    raw = dict(PreTrainedConfig.get_config_dict(name, revision=revision)[0])
    if repair(raw):
        with tempfile.TemporaryDirectory(prefix="moesec-") as folder:
            (Path(folder) / "config.json").write_text(json.dumps(raw), encoding="utf-8")
            config = AutoConfig.from_pretrained(folder).get_text_config()
    else:
        config = AutoConfig.from_pretrained(name, revision=revision).get_text_config()
    of(config)
    return config


def load_tokenizer(recipe) -> Any:
    name, revision = source(recipe.model_name_or_path, recipe.model_revision)
    return _load_tokenizer(replace(recipe, model_name_or_path=name, model_revision=revision))


def empty_model(config: PreTrainedConfig) -> torch.nn.Module:
    """The architecture without weights, for names and sizes."""
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config)


NGRAM_TABLE = "ple.ple_embedding.ngram_embedding"  # 38 of Qwen4's 103 GiB, read by token id


def one_gpu_map(model: torch.nn.Module, device: int | str = 0) -> dict[str, int | str]:
    """Put everything on one GPU except Qwen4's n-gram table.

    Transformers loads what the map does not name into host memory, and Qwen4 looks its n-gram table up wherever it
    is stored. Naming the table as "cpu" would be wrong: Accelerate would then copy it to the GPU in every forward pass.
    """
    tables = [name for name, _ in model.named_parameters() if NGRAM_TABLE in name]
    placed = {}
    for name, _ in chain(model.named_parameters(), model.named_buffers()):
        module = name.rpartition(".")[0]
        if name not in tables:
            # An entry covers every name it is a prefix of, so the table's parents are named tensor by tensor.
            parent = any(table.startswith(f"{module}.") for table in tables)
            placed[name if parent else module] = device
    return placed


def load_base(recipe, *, gpus: int = 1, gib_per_gpu: int = 54) -> torch.nn.Module:
    """Load the frozen base model for training. SecPO's reference uses these same weights."""
    name, revision = source(recipe.model_name_or_path, recipe.model_revision)
    options = dict(revision=revision, dtype=getattr(torch, recipe.torch_dtype), use_kernels=False,
                   attn_implementation=recipe.attn_implementation, trust_remote_code=recipe.trust_remote_code)
    if not recipe.use_cpu and gpus == 1:
        options["device_map"] = one_gpu_map(empty_model(load_config(name, revision)))
    elif not recipe.use_cpu:
        options.update(device_map="balanced", max_memory=dict.fromkeys(range(gpus), gib_per_gpu * 2**30))
    model = AutoModelForCausalLM.from_pretrained(name, **options)
    of(model.config)
    stray = {name for name, tensor in model.named_parameters()
             if not recipe.use_cpu and tensor.device.type != "cuda" and NGRAM_TABLE not in name}
    if stray:
        raise ValueError(f"{len(stray)} weights did not fit on the GPUs, for example {min(stray)}")
    if isinstance(options.get("device_map"), dict):
        model.hf_device_map = options["device_map"]  # the Trainer then leaves the placement alone
    model.name_or_path = model.config.name_or_path = recipe.model_name_or_path  # what a LoRA adapter records as its base
    model.config.use_cache = False
    if model.generation_config.eos_token_id is None:  # Ling's release names it only in config.json
        model.generation_config.eos_token_id = model.config.eos_token_id
    return model.requires_grad_(False)
