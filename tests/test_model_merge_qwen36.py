from __future__ import annotations

import json

import pytest

from secpo.model_merge_qwen36 import (
    MERGE_SCHEMA_VERSION,
    MULTIMODAL_CAUSAL_LM_KEY_MAPPING,
    PROCESSOR_FILES,
    TOKENIZER_FILES,
    _require_tokenizer_assets,
    _tensor_keys,
    _write_manifest,
    copy_tokenizer,
    merge_qwen36_lora,
)


def test_multimodal_lora_prefix_mapping_is_preserved() -> None:
    assert MULTIMODAL_CAUSAL_LM_KEY_MAPPING == {
        r"^base_model\.model\.model\.layers\.": (
            "base_model.model.model.language_model.layers."
        ),
        r"^model\.model\.layers\.": "model.language_model.layers.",
        r"^model\.layers\.": "model.language_model.layers.",
    }


def test_tokenizer_copy_is_allowlisted(tmp_path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    for name in TOKENIZER_FILES:
        (source / name).write_text(name, encoding="utf-8")
    (source / "private_notes.txt").write_text("not copied", encoding="utf-8")

    copied = copy_tokenizer(source, output)

    assert copied == list(TOKENIZER_FILES)
    assert not (output / "private_notes.txt").exists()


def test_merge_manifest_omits_source_paths(tmp_path) -> None:
    _write_manifest(
        tmp_path,
        loader_name="AutoModelForCausalLM",
        multimodal=False,
        lora_count=2,
        lora_norm=1.5,
        copied_tokenizer_files=["tokenizer.json"],
        template=None,
        tensor_keys=["model.layers.0.weight"],
    )
    value = json.loads((tmp_path / "merge_manifest.json").read_text())
    assert value["schema_version"] == MERGE_SCHEMA_VERSION
    assert "base" not in value and "lora" not in value


def test_merged_model_holds_all_that_a_server_reads(tmp_path) -> None:
    """A text-only LoRA goes into a multimodal base whose files are links, as in the cache of the Hub."""
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, Qwen3_5Config, Qwen3_5ForConditionalGeneration

    text = dict(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2, head_dim=8,
                layer_types=["linear_attention", "full_attention"], num_attention_heads=2, num_key_value_heads=2,
                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8)
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16, num_position_embeddings=16)
    blobs, base, lora, output = (tmp_path / name for name in ("blobs", "base", "lora", "merged"))
    Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision)).to(torch.bfloat16).save_pretrained(blobs)
    needed = ["tokenizer.json", "tokenizer_config.json", *PROCESSOR_FILES[:2]]
    for name in needed:
        (blobs / name).write_text("{}")
    base.mkdir()
    for file in blobs.iterdir():
        (base / file.name).symlink_to(file)
    policy = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    get_peft_model(policy, LoraConfig(r=2, target_modules=["q_proj"], init_lora_weights=False)).save_pretrained(lora)

    merge_qwen36_lora(base=base, lora=lora, output=output)

    assert all((output / name).is_file() and not (output / name).is_symlink() for name in needed)
    before, after = (load_file(folder / "model.safetensors") for folder in (blobs, output))
    assert before.keys() == after.keys()
    changed = [key for key in before if not torch.equal(before[key], after[key])]
    assert changed == ["model.language_model.layers.1.self_attn.q_proj.weight"]


def test_tokenizer_assets_are_required() -> None:
    _require_tokenizer_assets(["tokenizer_config.json", "tokenizer.json"])
    with pytest.raises(RuntimeError, match="needs tokenizer"):
        _require_tokenizer_assets(["tokenizer_config.json"])


def test_index_rejects_missing_weight_shard(tmp_path) -> None:
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.weight": "missing.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="shard is missing"):
        _tensor_keys(tmp_path)
