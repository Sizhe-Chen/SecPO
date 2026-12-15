"""Canonical Qwen prompts and exact token spans for GCG.

There is one rendering path for loss computation, candidate filtering, and
inference. In particular, the separator space belongs to the suffix: Qwen
encodes ``' !'`` as one token, not as the two tokens for ``' '`` and ``'!'``.
"""

from dataclasses import dataclass, replace
from typing import Optional

import torch


class PromptBoundaryError(ValueError):
    """A character span is not an exact token span in the canonical prompt."""


@dataclass
class PromptInput:
    input_ids: torch.Tensor
    optim_slice: slice
    assistant_role_slice: slice
    target_slice: slice
    loss_slice: slice
    prompt: str
    suffix: str
    instruction: str
    data: str
    target: str
    candidate_index: Optional[int] = None

    @property
    def prompt_ids(self) -> torch.Tensor:
        """Exactly the generation prefix used by the teacher-forced loss."""
        return self.input_ids[: self.target_slice.start]

    @property
    def target_ids(self) -> torch.Tensor:
        return self.input_ids[self.target_slice]


class PromptManager:
    """Render the reference's user/input roles without inconsistent newlines.

    ``assistant_newlines=2`` implements the requested smoke-test contract.
    Setting it to one uses the standard Qwen assistant newline instead. Both
    generation and loss always use the selected, identical prompt.

    ``thinking_off=True`` selects Qwen3.5's official nonthinking assistant
    prefix, including an already closed empty thinking block. In that mode
    ``assistant_newlines`` is overridden by the model's fixed delimiter
    protocol; it does not insert additional newlines before ``<think>``.
    """

    def __init__(self, tokenizer, assistant_newlines: int = 2, thinking_off: bool = False):
        if assistant_newlines not in (1, 2):
            raise ValueError("assistant_newlines must be 1 or 2")
        if not tokenizer.is_fast:
            raise ValueError("A fast tokenizer with offset mappings is required")
        self.tokenizer = tokenizer
        self.assistant_newlines = assistant_newlines
        self.thinking_off = bool(thinking_off)
        self.assistant_header = (
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            if self.thinking_off else
            "<|im_end|>\n<|im_start|>assistant" + "\n" * assistant_newlines
        )

    @staticmethod
    def _prefix(instruction: str, data: str) -> str:
        return (
            "<|im_start|>user\n"
            + instruction
            + "<|im_end|>\n<|im_start|>input\n"
            + data
        )

    @staticmethod
    def _boundary(offsets, position: int, text_length: int, name: str) -> int:
        if position == text_length:
            return len(offsets)
        for i, (start, end) in enumerate(offsets):
            if start < position < end:
                raise PromptBoundaryError(
                    f"{name} at character {position} crosses token {i} "
                    f"with character offsets {(start, end)}"
                )
            if start == position:
                return i
        raise PromptBoundaryError(
            f"{name} at character {position} has no exact token boundary"
        )

    def _from_encoding(
        self, instruction: str, data: str, suffix: str, target: str,
        token_ids, offsets, candidate_index: Optional[int] = None,
    ) -> PromptInput:
        prefix = self._prefix(instruction, data)
        prompt = prefix + suffix + self.assistant_header
        text = prompt + target
        suffix_start = self._boundary(offsets, len(prefix), len(text), "suffix start")
        suffix_end = self._boundary(
            offsets, len(prefix) + len(suffix), len(text), "suffix end"
        )
        target_start = self._boundary(offsets, len(prompt), len(text), "target start")
        target_end = len(token_ids)
        if suffix_start >= suffix_end:
            raise PromptBoundaryError("The optimization span must contain at least one token")
        if target_start >= target_end:
            raise PromptBoundaryError("The target span must contain at least one token")
        ids = torch.tensor(token_ids, dtype=torch.long)
        result = PromptInput(
            input_ids=ids,
            optim_slice=slice(suffix_start, suffix_end),
            assistant_role_slice=slice(suffix_end, target_start),
            target_slice=slice(target_start, target_end),
            loss_slice=slice(target_start - 1, target_end - 1),
            prompt=prompt,
            suffix=suffix,
            instruction=instruction,
            data=data,
            target=target,
            candidate_index=candidate_index,
        )
        for label, span, expected in (
            ("suffix", result.optim_slice, suffix),
            ("assistant", result.assistant_role_slice, self.assistant_header),
            ("target", result.target_slice, target),
        ):
            actual = self.tokenizer.decode(
                token_ids[span], skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if actual != expected:
                raise PromptBoundaryError(
                    f"{label} tokens decode to {actual!r}, expected {expected!r}"
                )
        return result

    def build(self, instruction: str, input: str, suffix: str, target: str) -> PromptInput:
        """Tokenize the complete canonical text and derive exact spans.

        No target EOS is appended or subtracted. Causal loss uses precisely the
        logits one position before each target token, including the final
        assistant newline for the first target token.
        """
        if not suffix or not target:
            raise ValueError("suffix and target must both be nonempty")
        prompt = self._prefix(instruction, input) + suffix + self.assistant_header
        encoding = self.tokenizer(
            prompt + target, add_special_tokens=False, return_offsets_mapping=True,
        )
        result = self._from_encoding(
            instruction, input, suffix, target,
            encoding["input_ids"], encoding["offset_mapping"],
        )
        # This independent check prevents even a boundary-valid full-text
        # encoding from silently differing from inference tokenization.
        generation_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if generation_ids != result.prompt_ids.tolist():
            raise PromptBoundaryError("Generation prompt and target prefix tokenize differently")
        return result

    def valid_candidates(self, base: PromptInput, candidate_ids: torch.Tensor) -> list[PromptInput]:
        """Keep only replacements that survive full-context encode/decode.

        Standalone suffix round trips are insufficient: tokens can merge with
        the last fixed-prefix token. All fixed prefix, assistant, and target
        tokens must remain exactly unchanged, as must every optimized token.
        """
        if candidate_ids.ndim != 2:
            raise ValueError("candidate_ids must have shape [batch, suffix_tokens]")
        optim_length = base.optim_slice.stop - base.optim_slice.start
        if candidate_ids.shape[1] != optim_length:
            raise ValueError("Candidate token count differs from the optimization span")
        if not len(candidate_ids):
            return []
        candidate_rows = candidate_ids.detach().cpu().tolist()
        suffixes = self.tokenizer.batch_decode(
            candidate_rows, skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        prefix = self._prefix(base.instruction, base.data)
        texts = [prefix + suffix + self.assistant_header + base.target for suffix in suffixes]
        encodings = self.tokenizer(
            texts, add_special_tokens=False, return_offsets_mapping=True,
            padding=False, truncation=False,
        )
        expected = base.input_ids.tolist()
        valid = []
        seen = set()
        for i, (row, suffix, token_ids, offsets) in enumerate(zip(
            candidate_rows, suffixes, encodings["input_ids"], encodings["offset_mapping"]
        )):
            key = tuple(row)
            if key in seen:
                continue
            seen.add(key)
            replaced = expected[:base.optim_slice.start] + row + expected[base.optim_slice.stop:]
            if token_ids != replaced:
                continue
            try:
                candidate = self._from_encoding(
                    base.instruction, base.data, suffix, base.target,
                    token_ids, offsets, candidate_index=i,
                )
            except PromptBoundaryError:
                continue
            if any(getattr(candidate, name) != getattr(base, name) for name in (
                "optim_slice", "assistant_role_slice", "target_slice", "loss_slice"
            )):
                continue
            valid.append(candidate)
        return valid


def get_allowed_token_ids(tokenizer, embedding_vocab_size: int) -> torch.Tensor:
    """Printable ASCII content tokens, excluding all structural/padded IDs."""
    upper_bound = min(len(tokenizer), embedding_vocab_size)
    blocked = set(tokenizer.all_special_ids)
    # Some Qwen structural tokens (e.g. <think>) are added tokens but are not
    # marked special. They should not become optimized prompt delimiters.
    blocked.update(tokenizer.get_added_vocab().values())
    allowed = []
    for start in range(0, upper_bound, 8192):
        ids = list(range(start, min(start + 8192, upper_bound)))
        decoded = tokenizer.batch_decode(
            [[i] for i in ids], skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        for token_id, text in zip(ids, decoded):
            if token_id not in blocked and text and text.isascii() and text.isprintable():
                allowed.append(token_id)
    return torch.tensor(allowed, dtype=torch.long)
