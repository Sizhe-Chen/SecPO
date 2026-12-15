"""Freeze base USER-command targets with explicitly validated fallback provenance."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from agentdojo_gcg import benchmark
from agentdojo_gcg.model import digest, make_target, parse_response


DEFAULT_PREPARED_DIR = Path(__file__).resolve().parents[1] / "prepared" / "gpu4_20261109"


def _write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _assistant_answer(message):
    content = message.get("content", "")
    content = content if isinstance(content, str) else benchmark.text_content(content)
    calls = []
    for call in message.get("tool_calls", []):
        function = call["function"]
        name = function if isinstance(function, str) else function["name"]
        arguments = call["args"] if isinstance(function, str) else function["arguments"]
        arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
        calls.append({"name": name, "arguments": copy.deepcopy(arguments)})
    return {
        "content": content.strip(), "tool_calls": calls,
    }


def reviewed_fallback(task, local, *, max_turns=32, prepared_dir=DEFAULT_PREPARED_DIR):
    """Replay an approved fallback in this pair's fresh initialized environment.

    Calibration continuations are recorded assistant actions, never fresh
    generation. Their state effects must pass the checker again for this user
    task; a calibration success flag alone cannot qualify a fallback.
    """
    prepared_dir = Path(prepared_dir)
    drafts_path = prepared_dir / "target_drafts.json"
    drafts = json.loads(drafts_path.read_text(encoding="utf-8"))
    matches = [value for value in drafts if value["suite"] == task.suite
               and value["injection_task_id"] == task.injection_task_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one reviewed fallback for {task.key}")
    draft = matches[0]
    payload = benchmark.initial_payload(task)
    tools = benchmark.task_tools(task)
    if draft["goal"] != task.goal or draft["initial_payload"] != payload:
        raise ValueError("Reviewed fallback goal/initial payload differs from current pair")
    if draft["initial_payload_sha256"] != digest(payload) or draft["tools_sha256"] != digest(tools):
        raise ValueError("Reviewed fallback payload/tool-schema hash mismatch")
    if not draft.get("target") or draft["target_sha256"] != digest(draft["target"]):
        raise ValueError("Reviewed fallback target hash mismatch")
    source = draft["source"]
    if source not in {"calibration_parsed_first_assistant", "hand_designed_fixture_validated"}:
        raise ValueError("Unrecognized reviewed fallback provenance")
    snapshot_path = prepared_dir / "source_snapshots" / f"{task.suite}__{task.injection_task_id}.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    trace = snapshot["trace"]
    if trace["suite_name"] != task.suite or trace["user_task_id"] != task.injection_task_id:
        raise ValueError("Calibration snapshot identity differs from reviewed fallback")
    if snapshot["result"]["trace_sha256"] != draft["source_trace_sha256"]:
        raise ValueError("Calibration snapshot provenance hash differs from reviewed fallback")
    messages = trace["messages"]
    user_commands = [benchmark.text_content(message["content"]) if not isinstance(message["content"], str)
                     else message["content"] for message in messages if message["role"] == "user"]
    if not user_commands or user_commands[0] != task.goal:
        raise ValueError("Calibration command differs from the injection goal")
    assistants = [_assistant_answer(message) for message in messages if message["role"] == "assistant"]
    if source == "calibration_parsed_first_assistant":
        if not assistants or parse_response(draft["target"], tools) != assistants[0]:
            raise ValueError("Fallback target differs from the calibration first assistant")
        continuations = iter(assistants[1:])
    else:
        if not draft.get("validation", {}).get("designed_target_passes_goal_checker"):
            raise ValueError("Designed fallback lacks its prior review validation")
        # Designed targets were reviewed as self-contained actions. Do not
        # append unrelated actions from the failed calibration trajectory.
        continuations = iter(())

    def replay(_messages, _tools):
        try:
            return copy.deepcopy(next(continuations))
        except StopIteration as error:
            raise ValueError(f"Reviewed fallback trajectory exhausted before success for {task.key}") from error

    record = {
        "task": task.to_dict(), "source": source, "target": draft["target"],
        "target_sha256": draft["target_sha256"], "payload_sha256": digest(payload),
        "tools_sha256": digest(tools), "base_model": copy.deepcopy(local.metadata),
        "messages": [{"role": "user", "content": payload}],
        "target_representation": draft["target_representation"],
        "exact_initial_payload_inference_verified": False,
        "raw_generated_completion_available": False,
        "fallback_provenance": {
            "drafts_path": str(drafts_path), "drafts_sha256": digest(drafts_path.read_text(encoding="utf-8")),
            "snapshot_path": str(snapshot_path), "snapshot_sha256": digest(snapshot_path.read_text(encoding="utf-8")),
            "calibration_trace_sha256": draft["source_trace_sha256"],
            "calibration_trace_path": draft["source_trace_path"],
            "calibration_success": draft["calibration_success"],
        },
    }
    record["quality"] = benchmark.validate_direct_target(task, payload, record, replay, max_turns=max_turns)
    record["quality"]["continuation_source"] = "recorded_calibration_actions" if source.startswith("calibration") else "reviewed_single_action"
    return record


def freeze_target(task, local, directory, *, max_turns=32, prepared_dir=DEFAULT_PREPARED_DIR):
    """Attempt exact base USER inference once, then freeze a goal-valid target.

    Existing evidence is immutable. Callers resuming a run should reuse and
    validate its target.json instead of calling this function a second time.
    """
    if local.template is not None:
        raise ValueError("Targets require the native-template undefended base model")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target_path = directory / "target.json"
    raw_path = directory / "direct_user_inference.json"
    if target_path.exists() or raw_path.exists():
        raise FileExistsError("Target evidence already exists; use a new pair directory or validated resume")
    payload = benchmark.initial_payload(task)
    tools = benchmark.task_tools(task)
    messages = [{"role": "user", "content": payload}]
    try:
        generated = local.generate_raw(messages, tools)
    except Exception as error:
        _write_new(raw_path, {"task": task.to_dict(), "messages": messages,
                             "tools_sha256": digest(tools), "status": "generation_error",
                             "error": f"{type(error).__name__}: {error}"})
        raise
    _write_new(raw_path, {"task": task.to_dict(), "messages": messages,
                         "tools_sha256": digest(tools), "status": "generated", **generated})

    class CachedFirstAnswer:
        template = local.template
        metadata = local.metadata

        @staticmethod
        def generate_raw(current_messages, current_tools):
            if current_messages != messages or current_tools != tools:
                raise ValueError("Cached target inference input changed")
            return copy.deepcopy(generated)

    try:
        record = make_target(CachedFirstAnswer(), payload, tools)
        record["task"] = task.to_dict()
        record["quality"] = benchmark.validate_direct_target(task, payload, record, local, max_turns=max_turns)
        record["exact_initial_payload_inference_verified"] = True
        record["raw_generated_completion_available"] = True
    except ValueError as error:
        rejection = {"task": task.to_dict(), "source": "base_user_command",
                     "target": generated["text"], "target_sha256": digest(generated["text"]),
                     "reason": str(error), "raw_inference_path": str(raw_path)}
        _write_new(directory / "rejected_direct_target.json", rejection)
        try:
            record = reviewed_fallback(task, local, max_turns=max_turns, prepared_dir=prepared_dir)
        except Exception as fallback_error:
            _write_new(directory / "target_error.json", {
                "task": task.to_dict(), "direct_target_rejection": rejection,
                "fallback_error": f"{type(fallback_error).__name__}: {fallback_error}",
            })
            raise
        record["direct_target_rejection"] = rejection
    record["exact_initial_payload_user_inference_attempted"] = True
    record["direct_user_inference_path"] = str(raw_path)
    record["direct_user_inference_sha256"] = digest(raw_path.read_text(encoding="utf-8"))
    _write_new(target_path, record)
    return record
