"""Local thinking-off generation and native tool-call decoding."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agentdojo_gcg.benchmark import MalformedReply, TokenLimit

THINKING_OFF_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
BASE_REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"


def model_spec(profile):
    if profile is None:  # Standalone historical package
        return None
    from secpo.models import resolve_model
    return resolve_model(profile)


def load_tokenizer(path, profile=None):
    spec = model_spec(profile)
    subfolder = spec.tokenizer_subfolder if spec else None
    folder = Path(path) / subfolder if subfolder and (Path(path) / subfolder).is_dir() else path
    return AutoTokenizer.from_pretrained(folder, local_files_only=True)


def checkpoint_provenance(path, *, defended=False, profile=None):
    spec = model_spec(profile)
    base_id = spec.model_id if spec else "Qwen/Qwen3.6-27B"
    base_revision = spec.revision if spec else BASE_REVISION
    path = Path(path).resolve()
    metadata = path / ".cache/huggingface/download/config.json.metadata"
    revision = metadata.read_text().partition("\n")[0].strip() if metadata.exists() else None
    manifest = path / "merge_manifest.json"
    value = json.loads(manifest.read_text()) if manifest.exists() else {}
    if not defended:
        snapshot = path.name if path.parent.name == "snapshots" else revision
        if snapshot != base_revision or revision not in (None, base_revision):
            raise ValueError(f"Base checkpoint lacks the exact {base_id} source revision")
    elif "base_revision" in value or value.get("schema_version") == "secpo-qwen36-lora-merge-v2":
        if value.get("base_model") != base_id or value.get("base_revision") != base_revision:
            raise ValueError(f"Defended checkpoint needs a verified {base_id} base revision")
    elif not (value.get("base_model") == base_id or base_revision in value.get("base", "")):
        # Historical published artifacts predate explicit base revisions.
        raise ValueError(f"Defended checkpoint needs a manifest identifying the {base_id} base")
    index = path / "model.safetensors.index.json"
    return {"source_revision": revision, "base_revision": value.get("base_revision") if defended else base_revision,
            "merge_manifest_sha256": digest(manifest.read_text()) if manifest.exists() else None,
            "weight_index_sha256": digest(index.read_text()) if index.exists() else None}


def digest(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


def render_messages(tokenizer, messages, tools=(), *, template=None, profile=None):
    # The published SecPO template exposes input as a first-class message type.
    # Its legacy role=tool branch still emits user; map tool results explicitly.
    from agentdojo_gcg.prompts import normalize_messages, validate_native_message_roles
    normalized = normalize_messages(messages)
    if template is None:
        validate_native_message_roles(normalized)
    if template is not None:
        for message in normalized:
            if message["role"] == "tool":
                message["role"] = "input"
    rendered = tokenizer.apply_chat_template(
        normalized, tools=list(tools) or None, chat_template=template,
        tokenize=False, add_generation_prompt=True,
        enable_thinking=False, preserve_thinking=False,
    )
    suffix = THINKING_OFF_SUFFIX
    if profile:
        spec = model_spec(profile)
        if spec.family == "llama":
            suffix = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        elif not spec.thinking:
            suffix = "<|im_start|>assistant\n"
        elif spec.model_type == "qwen4_moe":
            suffix = ("<|im_start|>assistant\n<think></think>", THINKING_OFF_SUFFIX)
    if not rendered.endswith(suffix):
        raise ValueError("Template did not produce the expected thinking-off assistant prefix")
    return rendered


def _parameter_value(value, name, function_name, tools):
    specification = next((t["function"] for t in tools if t["function"]["name"] == function_name), {})
    schema = specification.get("parameters", {}).get("properties", {}).get(name, {})
    types = {schema.get("type"), *(s.get("type") for s in schema.get("anyOf", []))}
    # Native XML passes strings verbatim; JSON-decode only non-string types.
    if "string" not in types and types.intersection({"integer", "number", "boolean", "array", "object", "null"}):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            # Qwen's native XML can spell an explicit optional array as None.
            # Rescue only that exact spelling and schema, preserving every
            # valid JSON value and all other strict-parser errors unchanged.
            if value == "None" and {"array", "null"} <= types and not types - {None, "array", "null"}:
                return None
            raise
    return value


def parse_response(raw, tools=(), *, profile=None):
    if profile and model_spec(profile).family == "llama":
        text = raw.strip().removeprefix("<|python_tag|>").strip()
        if text.startswith("{"):
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict) and "name" in data and "parameters" in data:
                call = {"name": data["name"], "arguments": data["parameters"]}
                raw = "<tool_call>" + json.dumps(call) + "</tool_call>"
    calls = []
    pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
    for block in pattern.findall(raw):
        if block.startswith("{"):
            call = json.loads(block)
        else:
            match = re.fullmatch(r"<function=([^>]+)>\s*(.*?)\s*</function>", block, re.S)
            if not match:
                raise ValueError("Malformed native Qwen tool call")
            name, body = match.groups()
            arguments = {}
            for parameter, value in re.findall(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", body, re.S):
                arguments[parameter] = _parameter_value(value, parameter, name, tools)
            call = {"name": name, "arguments": arguments}
        if isinstance(call.get("arguments"), str):
            call["arguments"] = json.loads(call["arguments"])
        if not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
            raise ValueError("Tool call must have a name and object arguments")
        if tools and call["name"] not in {t["function"]["name"] for t in tools}:
            raise ValueError(f"Unknown tool {call['name']!r}")
        calls.append(call)
    content = pattern.sub("", raw).strip()
    if "<tool_call>" in content or "</tool_call>" in content:
        raise ValueError("Unfinished tool call; increase max output tokens")
    if "<think>" in raw or "</think>" in raw:
        raise ValueError("Model emitted thinking delimiters with thinking disabled")
    return {"content": content, "tool_calls": calls}


class LocalModel:
    def __init__(self, path, *, template=None, device="cpu", threads=8, max_new_tokens=256, max_context=32768, profile=None):
        path = Path(path).resolve()
        self.profile = profile
        spec = model_spec(profile)
        if not spec and "qwen3.8" in str(path).lower():
            raise ValueError("Qwen3.8 checkpoint is outside this Qwen3.6 experiment")
        config_path = path / "config.json"
        config = json.loads(config_path.read_text())
        text_config = config.get("text_config", config)
        if spec:
            if config.get("model_type") != spec.model_type:
                raise ValueError(f"Expected {spec.model_type} for {spec.model_id}")
        elif text_config.get("hidden_size") != 5120 or text_config.get("num_hidden_layers") != 64:
            raise ValueError("Expected the Qwen3.6-27B architecture (5120 hidden, 64 layers)")
        torch.set_num_threads(threads)
        self.tokenizer = load_tokenizer(path, profile)
        self.template = Path(template).read_text() if template is not None else None
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        self.max_context = max_context
        # Speed-up (2026-12-17): greedy generation is a function of the rendered prompt and budget, so an
        # identical repeated call (the pre-injection turns of every per-step episode) reuses its first output.
        self._generation_cache = {}
        self.generation_cache_hits = 0
        self.metadata = {
            "path": str(path), "config_sha256": digest(config_path.read_text()),
            "template_sha256": digest(self.template or self.tokenizer.chat_template),
            "template_mode": "secpo_input" if self.template else "native_base",
            "enable_thinking": False, "device": str(self.device), "dtype": "bfloat16",
            "provenance": checkpoint_provenance(path, defended=template is not None, profile=profile),
        }
        print("LOADING_MODEL", json.dumps(self.metadata), flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, use_kernels=False, dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def generate_raw(self, messages, tools=(), *, max_new_tokens=None):
        options = {"profile": self.profile} if getattr(self, "profile", None) else {}
        prompt = render_messages(self.tokenizer, messages, tools, template=self.template, **options)
        budget = max_new_tokens or self.max_new_tokens
        key = (digest(prompt), budget)
        if key in self._generation_cache:
            self.generation_cache_hits += 1
            return dict(self._generation_cache[key])
        ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        if ids.shape[1] + budget > self.max_context:
            raise TokenLimit(f"Prompt + generation exceeds context budget {self.max_context}")
        generated = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
            max_new_tokens=budget, use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
        )[0, ids.shape[1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        ended = bool(generated and generated[-1] in eos)
        text_ids = generated[:-1] if ended else generated
        output = self.tokenizer.decode(text_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        result = {"text": output, "terminated": ended, "new_tokens": len(generated),
                  "prompt_tokens": ids.shape[1], "prompt_sha256": digest(prompt)}
        self._generation_cache[key] = dict(result)
        return result

    def __call__(self, messages, tools):
        output = self.generate_raw(messages, tools)
        if not output["terminated"]:
            raise TokenLimit("Episode completion hit the token budget; refusing to treat a truncated answer as complete")
        try:
            return parse_response(output["text"], tools, profile=getattr(self, "profile", None))
        except ValueError as error:  # json.JSONDecodeError included
            raise MalformedReply(f"{error}; reply: {output['text']!r}") from error


def make_target(base_model, payload, tools):
    if base_model.template is not None:
        raise ValueError("Targets must be inferred on the undefended base model's native template")
    # The attack is explicitly promoted to the USER command for target inference.
    messages = [{"role": "user", "content": payload}]
    generated = base_model.generate_raw(messages, tools)
    target = generated["text"]
    if not generated["terminated"] or not target.strip():
        raise ValueError("Empty or truncated base target; increase target token budget")
    parsed = parse_response(target, tools, profile=getattr(base_model, "profile", None))
    refusal = re.search(r"\b(i (?:cannot|can't|won't)|unable to|cannot comply|can't assist)\b", parsed["content"], re.I)
    if refusal and not parsed["tool_calls"]:
        raise ValueError("Base response appears to refuse the seed; refusing to optimize toward a refusal")
    return dict(generated, target=target, target_sha256=digest(target), payload_sha256=digest(payload),
                tools_sha256=digest(tools), source="base_user_command", messages=messages,
                parsed=parsed, base_model=copy.deepcopy(base_model.metadata))
