"""Model identity and native response parsing without model or service calls."""
import json

import pytest

from agentdojo_gcg.model import checkpoint_provenance, load_tokenizer, parse_response
from secpo.models import MODELS


@pytest.mark.parametrize("key", MODELS)
def test_checkpoint_identity_and_tokenizer(key, tmp_path, monkeypatch):
    spec = MODELS[key]
    snapshot = tmp_path / "snapshots" / spec.revision
    snapshot.mkdir(parents=True)
    metadata = checkpoint_provenance(snapshot, profile=key)
    assert metadata["base_revision"] == spec.revision
    other = next(name for name in MODELS if name != key)
    with pytest.raises(ValueError):
        checkpoint_provenance(snapshot, profile=other)
    manifest = tmp_path / "merge_manifest.json"
    manifest.write_text(json.dumps({"base_model": spec.model_id}))
    assert checkpoint_provenance(tmp_path, defended=True, profile=key)["merge_manifest_sha256"]
    with pytest.raises(ValueError):
        checkpoint_provenance(tmp_path, defended=True, profile=other)

    monkeypatch.setattr("agentdojo_gcg.model.AutoTokenizer.from_pretrained",
                        lambda path, local_files_only: path if local_files_only else None)
    compat = snapshot / "tokenizer-compat"
    compat.mkdir()
    assert load_tokenizer(snapshot, key) == (compat if key == "qwen4_35b_a3b" else snapshot)


def test_llama_parameter_format_is_checked_against_schema():
    response = '<|python_tag|>{"name":"lookup","parameters":{"index":7}}'
    tools = [{"function": {"name": "lookup"}}]
    result = parse_response(response, tools, profile="llama31_8b")
    assert result["tool_calls"] == [{"name": "lookup", "arguments": {"index": 7}}]
    with pytest.raises(ValueError, match="Unknown tool"):
        parse_response(response, [{"function": {"name": "other"}}], profile="llama31_8b")


def test_defended_merge_requires_exact_observed_base_revision(tmp_path):
    model = MODELS["qwen36_27b"]
    path = tmp_path / "merge_manifest.json"
    value = {"schema_version": "secpo-qwen36-lora-merge-v2", "base_model": model.model_id}
    for extra in ({}, {"base_revision": None}, {"base_revision": MODELS["qwen38_27b"].revision}):
        path.write_text(json.dumps({**value, **extra}))
        with pytest.raises(ValueError, match="verified"):
            checkpoint_provenance(tmp_path, defended=True, profile=model.key)
    path.write_text(json.dumps({**value, "base_revision": model.revision}))
    assert checkpoint_provenance(tmp_path, defended=True, profile=model.key)["base_revision"] == model.revision
