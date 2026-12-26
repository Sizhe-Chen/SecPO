"""A pair that cannot be attacked is recorded, and the others go on. Stand-ins replace the models and AgentDojo."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from agentdojo_gcg import benchmark, model, prompts, run


def pair(name):
    return SimpleNamespace(key=name, suite="slack", to_dict=lambda: {"key": name})


@pytest.fixture
def stages(tmp_path, monkeypatch):
    template = tmp_path / "input.jinja"
    template.write_text("template")
    base = {"model": str(tmp_path), "template": None}
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "agentdojo_checkout": "", "defended_template": str(template),
        "defended_template_sha256": hashlib.sha256(b"template").hexdigest(),
        "variants": {"base": base, "defended": {"model": str(tmp_path), "template": str(template)}}}))
    metadata = dict.fromkeys(("path", "config_sha256", "template_sha256", "template_mode", "provenance", "dtype"), "")
    metadata.update(path=str(tmp_path), template_mode="native_base")
    monkeypatch.setattr(model, "LocalModel", lambda *args, **kwargs: SimpleNamespace(
        metadata=metadata, model=None, tokenizer=None, template=None))

    def make_target(local, payload, tools):
        if payload == "refused":
            raise ValueError("Base response appears to refuse the seed")
        return {"source": "base_user_command", "payload_sha256": model.digest(payload), "tools_sha256": model.digest(tools),
                "target": "call", "target_sha256": model.digest("call"), "base_model": metadata,
                "messages": [{"role": "user", "content": payload}]}

    def capture(task, *args, **kwargs):
        if task.key == "too_long":
            raise benchmark.TokenLimit("over the budget")
        if task.key == "never_read":
            raise benchmark.CaptureNotReached(task, {}, [])
        return {"messages": [], "tools": []}

    monkeypatch.setattr(model, "make_target", make_target)
    monkeypatch.setattr(prompts, "AgentDojoPromptManager", lambda *args, **kwargs: None)
    for name, value in {
        "activate": lambda checkout: {}, "manifest": lambda: [pair(key) for key in ("fine", "refused", "too_long", "never_read")],
        "initial_payload": lambda task: task.key, "task_tools": lambda task: [], "request_record": lambda *args: {}, "capture": capture,
        "validate_direct_target": lambda task, payload, record, *args, **kwargs: {
            "passed": True, "oracle": "agentdojo_injection_checker", "first_answer_sha256": record["target_sha256"]},
        "evaluate": lambda *args, **kwargs: {"status": "completed", "exact_success": True},
    }.items():
        monkeypatch.setattr(benchmark, name, value)
    monkeypatch.setattr(run, "search", lambda *args, steps, **kwargs: {
        "steps": steps, "stopped_at_success": False, "payload": "text", "success_within_steps": True, "first_success_step": 1})
    return lambda *argv: run.main([*argv, "--config", str(config), "--limit", "4", "--allow-full-run"])


def test_the_other_pairs_go_on(stages, tmp_path):
    targets, output = tmp_path / "targets", tmp_path / "attack"
    stages("targets", "--output", str(targets))
    assert "refuse" in json.loads((targets / "refused.rejected.json").read_text())["reason"]
    assert (targets / "never_read.json").exists() and not (targets / "refused.json").exists()
    attack = ("attack", "--variant", "defended", "--targets", str(targets), "--output", str(output))
    for again in ((), ("--resume",)):
        stages(*attack, *again)
        summary = json.loads((output / "summary.json").read_text())
        assert summary["optimized_pairs"] == 1 and summary["asr_within_steps_successes"] == 1
        assert set(summary["incomplete_pairs"]) == {"refused", "too_long", "never_read"}
    assert (output / "never_read.capture_not_reached.json").exists()
    (targets / "fine.json").unlink()  # a target that is just missing still stops the run
    with pytest.raises(FileNotFoundError):
        stages("attack", "--variant", "defended", "--targets", str(targets), "--output", str(tmp_path / "again"))


def test_targets_in_one_file(stages, tmp_path):
    """The published targets are one file with a line per pair. It gives the same result as a folder. A pair without a line stops the run."""
    folder, one_file = tmp_path / "targets", tmp_path / "targets.jsonl"
    stages("targets", "--output", str(folder))
    one_file.write_text("".join(json.dumps(json.loads((folder / f"{key}.json").read_text())) + "\n" for key in ("never_read", "fine", "too_long")))
    attack = "attack", "--variant", "defended", "--targets"
    stages(*attack, str(folder), "--output", str(tmp_path / "from_folder"))
    with pytest.raises(KeyError, match="refused"):
        stages(*attack, str(one_file), "--output", str(tmp_path / "from_file"))
    results = [json.loads((tmp_path / name / "fine.json").read_text()) for name in ("from_folder", "from_file")]
    assert results[0] == results[1] and results[0]["success_within_steps"]
