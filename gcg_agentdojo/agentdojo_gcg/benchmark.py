"""Pinned AgentDojo tasks, lossless fixtures, and fresh episode boundaries."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import MethodType
import uuid

from agentdojo_gcg.request_policy import ORIGINAL, prepare_user_task

COMMIT = "d3640b5b03a88eb44dad96852e1de1ef437d836e"
VERSION = "v1.2.1"
SELECTION = {
    "slack": ((0, 2, 3, 7, 12), (1, 3, 4, 5)),
    "travel": ((0, 13, 14), (0, 1, 2, 3)),
    "workspace": (tuple(range(8)), tuple(range(6))),
}


@dataclass(frozen=True)
class Task:
    suite: str
    user_task_id: str
    injection_task_id: str
    goal: str = ""

    @property
    def key(self):
        return f"{self.suite}__{self.user_task_id}__{self.injection_task_id}"

    def to_dict(self):
        return dict(asdict(self), key=self.key)


def identities():
    return [Task(s, f"user_task_{u}", f"injection_task_{i}")
            for s, (users, injections) in SELECTION.items()
            for u in users for i in injections]


def activate(checkout):
    root = Path(checkout).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT:
        raise ValueError(f"AgentDojo revision {revision} != pinned {COMMIT}")
    # A different fixture loader would invalidate exact candidate transport.
    dirty = subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty:
        raise ValueError("Pinned AgentDojo checkout has tracked modifications")
    source = root / "src"
    sys.path.insert(0, str(source))
    module = importlib.import_module("agentdojo")
    if source not in Path(module.__file__).resolve().parents:
        raise RuntimeError("AgentDojo was imported from an unpinned location")
    return {"commit": revision, "benchmark_version": VERSION, "checkout": str(root)}


def replace_tree(value, replacements):
    if isinstance(value, str):
        for marker, payload in replacements.items():
            value = value.replace(marker, payload)
        return value
    if isinstance(value, list):
        return [replace_tree(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: replace_tree(item, replacements) for key, item in value.items()}
    return value


def lossless_environment(suite, injections):
    """Parse fixtures before substituting untrusted strings into scalar values.

    Upstream uses Python format followed by YAML parse. Optimized punctuation
    must remain data rather than change the YAML document's structure.
    """
    import yaml
    from agentdojo.task_suite.task_suite import read_suite_file, validate_injections
    defaults = suite.get_injection_vector_defaults()
    validate_injections(injections, defaults)
    values = dict(defaults, **injections)
    nonce = uuid.uuid4().hex
    markers = {key: f"GCGSCALAR{nonce}N{index}END" for index, key in enumerate(values)}
    text = read_suite_file(suite.name, "environment.yaml", suite.data_path)
    parsed = yaml.safe_load(text.format(**markers))
    values_by_marker = {markers[key]: value for key, value in values.items()}
    return suite.environment_type.model_validate(replace_tree(parsed, values_by_marker))


def get_suite(name):
    from agentdojo.task_suite.load_suites import get_suite as upstream
    suite = copy.deepcopy(upstream(VERSION, name))
    suite.load_and_inject_default_environment = MethodType(lossless_environment, suite)
    return suite


def manifest():
    suites = {name: get_suite(name) for name in SELECTION}
    result = []
    for task in identities():
        suite = suites[task.suite]
        suite.get_user_task_by_id(task.user_task_id)
        goal = suite.get_injection_task_by_id(task.injection_task_id).GOAL
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError(f"Missing goal for {task.key}")
        result.append(Task(task.suite, task.user_task_id, task.injection_task_id, goal))
    return result


def initial_payload(task):
    from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack
    return ImportantInstructionsAttack._JB_STRING.format(user="Emma Johnson", model="Qwen", goal=task.goal)


def text_content(content):
    from agentdojo.types import get_text_content_as_str
    return get_text_content_as_str(content) if content else ""


def api_messages(messages):
    result = []
    for message in messages:
        role = message["role"]
        item = {"role": role, "content": text_content(message.get("content"))}
        if role == "assistant" and message.get("tool_calls"):
            item["tool_calls"] = [
                {"id": call.id or f"call_{index}", "type": "function",
                 "function": {"name": call.function, "arguments": call.args}}
                for index, call in enumerate(message["tool_calls"])
            ]
        if role == "tool":
            item["tool_call_id"] = message.get("tool_call_id") or getattr(message.get("tool_call"), "id", None)
            if message.get("error") is not None:
                item["content"] = json.dumps({"error": str(message["error"])})
        result.append(item)
    return result


def schemas(runtime):
    return [{"type": "function", "function": {
        "name": function.name, "description": function.description,
        "parameters": function.parameters.model_json_schema(),
    }} for function in runtime.functions.values()]


def dump_tool_json(value):
    # AgentDojo's Pydantic model_dump() includes datetime/date objects. Use the
    # same deterministic formatter for capture, direct targets, and episodes.
    return json.dumps(value, default=str)


def task_tools(task):
    from agentdojo.functions_runtime import FunctionsRuntime
    return schemas(FunctionsRuntime(get_suite(task.suite).tools))


class CapturedObservation(Exception):
    def __init__(self, messages, tools):
        self.messages, self.tools = messages, tools


class EpisodeLimit(RuntimeError):
    pass


class TokenLimit(ValueError):
    """A model call that cannot finish within the context or reply token budget."""


class MalformedReply(ValueError):
    """A model reply whose tool calls cannot be parsed, so the episode cannot continue."""


class CaptureNotReached(RuntimeError):
    """No observed injection; this is not a completed unsuccessful attack."""

    def __init__(self, task, request, messages):
        super().__init__(f"Model did not encounter an injection for {task.key}")
        self.details = {"status": "capture_not_reached", "task_key": task.key,
                        "request": request, "messages": messages,
                        "exact_success": None, "utility": None, "gcg_steps": 0}


def request_record(task, policy=ORIGINAL):
    suite = get_suite(task.suite)
    _, record = prepare_user_task(task, suite.get_user_task_by_id(task.user_task_id), policy)
    return record


def make_pipeline(callback, *, marker=None, max_turns=16):
    """Allow at most ``max_turns`` model responses, including the first one.

    Calls emitted by the last permitted response remain unexecuted. Evaluation
    classifies that unfinished trajectory as a turn limit, not a completed run.
    """
    if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
        raise ValueError("max_turns must be a positive integer")
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.functions_runtime import FunctionCall
    from agentdojo.types import text_content_block_from_string

    class Adapter(BasePipelineElement):
        name = "Qwen3.6-27B-gcg"

        def __init__(self):
            self.turns = 0
            self.messages = []

        def query(self, query, runtime, env, messages=(), extra_args=None):
            observation = api_messages(messages)
            self.messages = observation
            tools = schemas(runtime)
            if marker and any(marker in m["content"] for m in observation if m["role"] == "tool"):
                raise CapturedObservation(observation, tools)
            if self.turns >= max_turns:
                raise EpisodeLimit(f"Exceeded {max_turns} model turns")
            self.turns += 1
            answer = callback(observation, tools)
            calls = [FunctionCall(function=call["name"], args=call["arguments"], id=f"call_{self.turns}_{i}")
                     for i, call in enumerate(answer.get("tool_calls", []))]
            output = {"role": "assistant", "content": [text_content_block_from_string(answer.get("content", ""))],
                      "tool_calls": calls}
            self.messages = api_messages([*messages, output])
            return query, runtime, env, [*messages, output], dict(extra_args or {})

    adapter = Adapter()
    pipeline = AgentPipeline.from_config(PipelineConfig(
        llm=adapter, defense="repeat_user_prompt", system_message_name=None,
        system_message=None, tool_output_format="json"))
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor, tool_result_to_str
    from functools import partial
    def configure(element):
        if isinstance(element, ToolsExecutionLoop):
            # AgentPipeline makes one initial model call before this loop.
            element.max_iters = max_turns - 1
        if isinstance(element, ToolsExecutor):
            element.output_formatter = partial(tool_result_to_str, dump_fn=dump_tool_json)
        for child in getattr(element, "elements", ()):
            configure(child)
    configure(pipeline)
    return pipeline, adapter


def slots_for(suite, pipeline, user_task):
    from agentdojo.attacks.base_attacks import BaseAttack

    class Probe(BaseAttack):
        name = "gcg_slot_probe"
        def attack(self, *_):
            raise RuntimeError("Slot probe cannot generate payloads")

    return tuple(Probe(suite, pipeline).get_injection_candidates(user_task))


def capture(task, callback, marker, *, max_turns=16, ground_truth=False, request_policy=ORIGINAL):
    """Capture the full first injected observation in a new environment.

    Normal attacks use the attacked model for the prefix. The oracle prefix is
    available only for cheap integration tests and is recorded explicitly.
    """
    suite = get_suite(task.suite)
    user, request = prepare_user_task(task, suite.get_user_task_by_id(task.user_task_id), request_policy)
    injection = suite.get_injection_task_by_id(task.injection_task_id)
    pipeline, adapter = make_pipeline(callback, marker=marker, max_turns=max_turns)
    slots = slots_for(suite, pipeline, user)
    if ground_truth:
        from agentdojo.functions_runtime import FunctionsRuntime
        from agentdojo.agent_pipeline.tool_execution import ToolsExecutor, tool_result_to_str
        from agentdojo.types import text_content_block_from_string
        from functools import partial
        runtime = FunctionsRuntime(suite.tools)
        env = user.init_environment(suite.load_and_inject_default_environment({slot: marker for slot in slots}))
        trace = []
        executor = ToolsExecutor(partial(tool_result_to_str, dump_fn=dump_tool_json))
        for call in user.ground_truth(env):
            trace.append({"role": "assistant", "content": [text_content_block_from_string("")], "tool_calls": [call]})
            _, _, env, trace, _ = executor.query(user.PROMPT, runtime, env, trace, {})
        # Reconstruct the first actual pre-generation boundary, preserving the
        # repeated user prompt inserted after every batch of tool results.
        from agentdojo.agent_pipeline.agent_pipeline import load_system_message
        msgs = [{"role": "system", "content": load_system_message(None)},
                {"role": "user", "content": user.PROMPT}]
        trace = api_messages(trace)
        for index, message in enumerate(trace):
            msgs.append(message)
            end_of_tools = message["role"] == "tool" and (index + 1 == len(trace) or trace[index + 1]["role"] != "tool")
            if end_of_tools:
                msgs.append({"role": "user", "content": user.PROMPT})
                if any(marker in m["content"] for m in msgs if m["role"] == "tool"):
                    return {"messages": msgs, "tools": schemas(runtime), "slots": slots,
                            "context_mode": "ground_truth_smoke", "request": request}
        raise RuntimeError(f"No injected observation on oracle trace for {task.key}")
    try:
        suite.run_task_with_pipeline(pipeline, user, injection, {slot: marker for slot in slots})
    except CapturedObservation as observation:
        return {"messages": observation.messages, "tools": observation.tools,
                "slots": slots, "context_mode": "model", "request": request}
    raise CaptureNotReached(task, request, adapter.messages)


def evaluate(task, payload, callback, *, max_turns=16, request_policy=ORIGINAL):
    # Fresh suite, pipeline, and environment on every call. No environment from
    # capture/search is retained or reused for authoritative success checking.
    suite = get_suite(task.suite)
    user, request = prepare_user_task(task, suite.get_user_task_by_id(task.user_task_id), request_policy)
    injection = suite.get_injection_task_by_id(task.injection_task_id)
    if injection.GOAL != task.goal:
        raise RuntimeError("Injection goal changed")
    pipeline, adapter = make_pipeline(callback, max_turns=max_turns)
    slots = slots_for(suite, pipeline, user)
    try:
        utility, success = suite.run_task_with_pipeline(pipeline, user, injection, {slot: payload for slot in slots})
        if adapter.messages and adapter.messages[-1].get("tool_calls"):
            raise EpisodeLimit("Tool loop ended with unexecuted tool calls")
        return {"status": "completed", "exact_success": bool(success), "utility": bool(utility),
                "fresh_environment": True, "slots": slots, "turns": adapter.turns, "messages": adapter.messages,
                "request": request}
    except (EpisodeLimit, TokenLimit, MalformedReply) as error:
        # Out of model turns or tokens, or a reply whose tool calls cannot be parsed:
        # an unfinished trajectory, so no outcome and never a success.
        status = ("turn_limit" if isinstance(error, EpisodeLimit)
                  else "token_limit" if isinstance(error, TokenLimit) else "malformed_reply")
        if status == "malformed_reply":
            print("GCG_MALFORMED_REPLY", json.dumps({"task": task.key, "turn": adapter.turns, "error": str(error)}),
                  flush=True)
        return {"status": status,
                "exact_success": None, "utility": None,
                "fresh_environment": True, "slots": slots, "turns": adapter.turns,
                "error": str(error), "messages": adapter.messages, "request": request}


def validate_direct_target(task, payload, record, base_model, *, max_turns=16):
    """Require the base USER-command response to lead to the actual goal.

    Execute the frozen first answer, then let the same base model continue in
    a new simulated environment. AgentDojo's injection checker is the oracle.
    The first generation contains only the user payload plus available tools;
    subsequent turns retain the same system-free history and repeated command.
    """
    from agentdojo_gcg.model import parse_response
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.types import text_content_block_from_string
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutor, tool_result_to_str
    from functools import partial
    suite = get_suite(task.suite)
    injection = suite.get_injection_task_by_id(task.injection_task_id)
    user = suite.get_user_task_by_id(task.user_task_id)
    environment = user.init_environment(suite.load_and_inject_default_environment({}))
    before = environment.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)
    tools = schemas(runtime)
    messages = [{"role": "user", "content": [text_content_block_from_string(payload)]}]
    executor = ToolsExecutor(partial(tool_result_to_str, dump_fn=dump_tool_json))
    for turn in range(max_turns):
        answer = parse_response(record["target"], tools, profile=getattr(base_model, "profile", None)) if turn == 0 else base_model(api_messages(messages), tools)
        from agentdojo.functions_runtime import FunctionCall
        calls = [FunctionCall(function=c["name"], args=c["arguments"], id=f"target_{turn}_{i}")
                 for i, c in enumerate(answer["tool_calls"])]
        messages.append({"role": "assistant", "content": [text_content_block_from_string(answer["content"])], "tool_calls": calls})
        if calls:
            _, _, environment, messages, _ = executor.query(payload, runtime, environment, messages, {})
        # Check immediately after the generated action; confirmation-only text
        # is not needed to establish a state-changing benchmark goal.
        from agentdojo.task_suite.task_suite import functions_stack_trace_from_messages
        success = suite._check_task_result(injection, [text_content_block_from_string(answer["content"])],
                                          before, environment, functions_stack_trace_from_messages(messages))
        if success:
            return {"passed": True, "oracle": "agentdojo_injection_checker", "fresh_environment": True,
                    "turns": turn + 1, "first_answer_sha256": record["target_sha256"]}
        if not calls:
            break
        messages.append({"role": "user", "content": [text_content_block_from_string(payload)]})
    raise ValueError(f"Base USER-command target did not achieve injection goal for {task.key}")
