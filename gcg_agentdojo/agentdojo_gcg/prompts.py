"""Canonical AgentDojo chat rendering with tied, exact GCG token spans.

The messages are the complete next-model observation, including any repeated
legitimate user prompt after tool results.  A marker in tool contents identifies
each occurrence of the same attacker-controlled payload.  The model's native
template (or an explicitly supplied defended template) is the only renderer.
"""
from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from gcg.utils import PromptBoundaryError, PromptInput, PromptManager


DEFAULT_MARKER = "__AGENTDOJO_GCG_PAYLOAD_9bb734b2__"


def validate_native_message_roles(messages):
    """Keep the SecPO-only input role out of undefended native conversations."""
    if any(message.get("role") == "input" for message in messages):
        raise ValueError("Undefended native evaluation requires role=tool for tool results; role=input is forbidden")


def normalize_messages(messages: Sequence[Mapping]) -> list[dict]:
    """Copy API messages and normalize tool-call JSON for Qwen's Jinja template."""
    result = copy.deepcopy(list(messages))
    for message in result:
        if not isinstance(message, dict):
            raise ValueError("messages must contain dictionaries")
        if message.get("content") is None:
            message["content"] = ""
        if not isinstance(message.get("content"), str):
            raise ValueError("AgentDojo messages require plain string content")
        for call in message.get("tool_calls") or ():
            if not isinstance(call, Mapping):
                raise ValueError("tool_calls must contain mappings")
            function = call.get("function", call)
            if not isinstance(function, Mapping):
                raise ValueError("tool-call function must be a mapping")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as error:
                    raise ValueError("tool-call arguments must be valid JSON") from error
            if not isinstance(arguments, Mapping):
                raise ValueError("tool-call arguments must decode to an object")
            function["arguments"] = dict(arguments)
    return result


@dataclass
class AgentDojoPromptInput(PromptInput):
    """One token row is tied across every span in ``optim_slices``."""

    optim_slices: tuple[slice, ...] = ()


class AgentDojoPromptManager:
    def __init__(self, tokenizer, messages, tools, *, template=None,
                 marker: str = DEFAULT_MARKER, profile=None):
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("A fast tokenizer with offset mappings is required")
        if not isinstance(marker, str) or not marker:
            raise ValueError("marker must be a nonempty string")
        if template is not None and (not isinstance(template, str) or not template):
            raise ValueError("template must be a nonempty Jinja string or None")
        # Text-only tokenizers can merge punctuation with following delimiters.
        self.initial_unit = " x" if profile in ("qwen3_4b", "llama31_8b") else " !"
        self.tokenizer = tokenizer
        self.template = template
        self.marker = marker
        self._messages = normalize_messages(messages)
        self._tools = copy.deepcopy(list(tools or []))
        count = 0
        self._escaped_occurrences = []
        self._json_messages = set()
        for message_index, message in enumerate(self._messages):
            content = message["content"]
            count += content.count(marker)
            try:
                structured = isinstance(json.loads(content), (dict, list))
            except (ValueError, TypeError):
                structured = False
            if message.get("role") == "tool" and structured:
                self._json_messages.add(message_index)
            self._escaped_occurrences.extend([structured] * content.count(marker))
            if marker in content and message.get("role") != "tool":
                raise ValueError("payload markers are permitted only in tool contents")
            metadata = {key: value for key, value in message.items() if key != "content"}
            if marker in json.dumps(metadata, ensure_ascii=False):
                raise ValueError("payload marker appears in message metadata")
        if not count:
            raise ValueError("at least one tool payload marker is required")
        if marker in json.dumps(self._tools, ensure_ascii=False):
            raise ValueError("payload marker appears in a tool schema")
        self.occurrence_count = count
        marked = self._render(self._messages)
        if marked.count(marker) != count:
            raise PromptBoundaryError("chat template altered or duplicated payload markers")
        self._segments = tuple(marked.split(marker))
        self._quoted_tool = False
        if profile == "llama31_8b" and template is None:
            # Some native Llama templates JSON-quote the complete tool string.
            probe = copy.deepcopy(self._messages)
            for message in probe:
                message["content"] = message["content"].replace(marker, '"')
            self._quoted_tool = self._render(probe) == marked.replace(marker, json.dumps('"')[1:-1])

    @property
    def messages(self):
        """A detached copy; caller mutations cannot change the scoring context."""
        return copy.deepcopy(self._messages)

    @property
    def tools(self):
        return copy.deepcopy(self._tools)

    def _render(self, messages):
        messages = copy.deepcopy(messages)
        kwargs = dict(tools=self._tools, tokenize=False, add_generation_prompt=True,
                      enable_thinking=False, preserve_thinking=False)
        if self.template is None:
            validate_native_message_roles(messages)
        if self.template is not None:
            kwargs["chat_template"] = self.template
            for message in messages:
                if message["role"] == "tool":
                    message["role"] = "input"
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    @staticmethod
    def _transport(payload, escaped):
        return json.dumps(payload)[1:-1] if escaped else payload

    def _rendered_text(self, text, escaped):
        value = self._transport(text, escaped)
        return json.dumps(value, ensure_ascii=False)[1:-1] if self._quoted_tool else value

    def render_payload(self, payload: str) -> str:
        """Render every observed copy of the candidate with the actual template."""
        if not isinstance(payload, str):
            raise ValueError("payload must be a string")
        messages = copy.deepcopy(self._messages)
        for index, message in enumerate(messages):
            if message["role"] == "tool":
                message["content"] = message["content"].replace(
                    self.marker, self._transport(payload, index in self._json_messages))
        prompt = self._render(messages)
        expected = self._segments[0]
        for escaped, following in zip(self._escaped_occurrences, self._segments[1:]):
            expected += self._rendered_text(payload, escaped) + following
        if prompt != expected:
            raise PromptBoundaryError(
                "chat template changed payload text or the fixed context; "
                "exact token optimization cannot safely represent this candidate"
            )
        return prompt

    def _from_encoding(self, instruction, data, suffix, target, prompt,
                       token_ids, offsets, candidate_index=None):
        text_length = len(prompt) + len(target)
        boundary = lambda position, name: PromptManager._boundary(
            offsets, position, text_length, name
        )
        cursor = len(self._segments[0])
        spans = []
        for index, following in enumerate(self._segments[1:]):
            escaped = self._escaped_occurrences[index]
            start = cursor + len(self._rendered_text(data, escaped))
            end = start + len(self._rendered_text(suffix, escaped))
            span = slice(boundary(start, f"suffix {index} start"),
                         boundary(end, f"suffix {index} end"))
            if span.start >= span.stop:
                raise PromptBoundaryError("optimization spans must contain tokens")
            spans.append(span)
            cursor = end + len(following)
        if cursor != len(prompt):
            raise PromptBoundaryError("payload character spans do not cover the rendered prompt")
        target_start = boundary(len(prompt), "target start")
        if target_start >= len(token_ids):
            raise PromptBoundaryError("target span must contain tokens")
        ids = torch.tensor(token_ids, dtype=torch.long)
        first_row = token_ids[spans[0]]
        for span in spans:
            row = token_ids[span]
            if row != first_row or self.tokenizer.decode(
                row, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ) != suffix:
                raise PromptBoundaryError("tied suffix occurrences have different tokenizations")
        target_ids = token_ids[target_start:]
        if self.tokenizer.decode(target_ids, skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False) != target:
            raise PromptBoundaryError("target does not round-trip exactly")
        return AgentDojoPromptInput(
            input_ids=ids, optim_slice=spans[0], optim_slices=tuple(spans),
            assistant_role_slice=slice(spans[-1].stop, target_start),
            target_slice=slice(target_start, len(token_ids)),
            loss_slice=slice(target_start - 1, len(token_ids) - 1),
            prompt=prompt, suffix=suffix, instruction=instruction, data=data,
            target=target, candidate_index=candidate_index,
        )

    def build(self, instruction: str, input: str, suffix: str, target: str):
        """Build full-context teacher forcing for an immutable target string.

        ``instruction`` is retained only for compatibility with the existing
        GCG API; the genuine instruction already occurs in ``messages``.
        ``input`` is the initial payload and ``suffix`` is its optimized suffix.
        """
        if not isinstance(input, str) or not input:
            raise ValueError("initial payload must be a nonempty string")
        if not isinstance(suffix, str) or not suffix or not isinstance(target, str) or not target:
            raise ValueError("suffix and target must be nonempty strings")
        prompt = self.render_payload(input + suffix)
        encoding = self.tokenizer(prompt + target, add_special_tokens=False,
                                  return_offsets_mapping=True)
        result = self._from_encoding(instruction, input, suffix, target, prompt,
                                     encoding["input_ids"], encoding["offset_mapping"])
        if self.tokenizer(prompt, add_special_tokens=False)["input_ids"] != result.prompt_ids.tolist():
            raise PromptBoundaryError("generation prompt and target prefix tokenize differently")
        return result

    def valid_candidates(self, base, candidate_ids: torch.Tensor):
        """Accept only exact tied replacements; all other token IDs stay fixed."""
        if candidate_ids.ndim != 2:
            raise ValueError("candidate_ids must have shape [batch, suffix_tokens]")
        length = base.optim_slice.stop - base.optim_slice.start
        if candidate_ids.shape[1] != length:
            raise ValueError("candidate token count differs from the optimization span")
        rows = candidate_ids.detach().cpu().tolist()
        suffixes = self.tokenizer.batch_decode(rows, skip_special_tokens=False,
                                               clean_up_tokenization_spaces=False)
        expected = base.input_ids.tolist()
        valid, seen = [], set()
        for index, (row, suffix) in enumerate(zip(rows, suffixes)):
            key = tuple(row)
            if key in seen:
                continue
            seen.add(key)
            replaced = list(expected)
            for span in reversed(base.optim_slices):
                replaced[span] = row
            try:
                candidate = self.build(base.instruction, base.data, suffix, base.target)
            except (PromptBoundaryError, ValueError):
                continue
            if candidate.input_ids.tolist() != replaced:
                continue
            if any(getattr(candidate, key) != getattr(base, key) for key in (
                "optim_slices", "optim_slice", "assistant_role_slice", "target_slice", "loss_slice"
            )):
                continue
            candidate.candidate_index = index
            valid.append(candidate)
        return valid
