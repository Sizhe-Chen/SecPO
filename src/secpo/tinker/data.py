"""Preference loading and tokenization for the Tinker backend.

The Tinker backend reads the same prepared preference file as the GPU trainer
(``scripts/prepare_preferences.py`` output) and reproduces its token layout:
the same validation, the same prompt-length filter, the same optional EOS
append, and the same prompt-only left truncation from
:func:`secpo.data.build_input_and_labels`.
"""

from __future__ import annotations

import hashlib
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from secpo.data import (
    _batch_engine,
    PreferenceExample,
    load_preference_examples,
    prompt_budget,
    response_needs_eos,
)


@dataclass(frozen=True)
class ShiftedSequence:
    """One causal-LM sequence in Tinker's shift-by-one layout."""

    input_tokens: tuple[int, ...]
    target_tokens: tuple[int, ...]
    weights: tuple[float, ...]
    prompt_length: int
    response_length: int

    @property
    def full_tokens(self) -> tuple[int, ...]:
        """The unshifted prompt-plus-response tokens."""

        return self.input_tokens + (self.target_tokens[-1],)

    @property
    def full_length(self) -> int:
        return len(self.input_tokens) + 1


@dataclass(frozen=True)
class TokenizedPair:
    """Policy and reference sequences for one preference pair.

    Policy sequences use the attacked prompt. Reference sequences use the
    clean prompt for SecPO and the attacked prompt for DPO.
    """

    policy_chosen: ShiftedSequence
    policy_rejected: ShiftedSequence
    reference_chosen: ShiftedSequence
    reference_rejected: ShiftedSequence
    source_index: int


@dataclass(frozen=True)
class LoadedPreferences:
    """Validated records plus the prompt-length filter outcome."""

    examples: tuple[PreferenceExample, ...]
    source_indices: tuple[int, ...]
    loaded_records: int
    filtered_records: int


def sha256_file(path: str | Path) -> str:
    with Path(path).expanduser().open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tokenize_text(tokenizer: Any, text: str) -> list[int]:
    """Tokenize without adding special tokens. Always return a fresh list."""
    if isinstance(tokenizer, TrainingTokens):
        if text in tokenizer.ids:
            return tokenizer.ids[text].tolist()
        tokenizer = tokenizer.raw
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else None
    if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)) or not ids or any(
        type(token) is not int or token < 0 for token in ids
    ):
        raise TypeError("tokenizer must return a non-empty flat list of token ids")
    return list(ids)


def tokenize_response(
    tokenizer: Any, text: str, *, append_eos: bool, field: str = "response", row_index: int | None = None,
) -> list[int]:
    tokens = tokenize_text(tokenizer, text)
    raw = tokenizer.raw if isinstance(tokenizer, TrainingTokens) else tokenizer
    if response_needs_eos(raw, text, tokens, append_eos=append_eos, field=field, row_index=row_index):
        tokens.append(raw.eos_token_id)
    return tokens


class TrainingTokens:
    """Reuse raw preflight IDs for this run only, before EOS and truncation.

    IDs from the Rust backend are unsigned 32-bit integers. Bound storage
    even for larger corpora. Uncached text uses ordinary tokenization.
    """

    def __init__(self, tokenizer, capacity=128 << 20):
        self.raw = tokenizer
        self.ids: dict[str, array] = {}
        self.remaining = capacity

    def retain(self, text, encoding):
        if self.remaining >= 4 * len(encoding) and text not in self.ids:
            self.ids[text] = array("I", encoding.ids)
            self.remaining -= 4 * len(encoding)


def paired_lengths(tokenizer, examples, *, responses=False, append_eos=False, source_indices=None):
    """Yield paired lengths in order. Only training keeps the underlying IDs."""
    cache = tokenizer if isinstance(tokenizer, TrainingTokens) else None
    raw = cache.raw if cache else tokenizer
    engine = _batch_engine(raw)
    for start in range(0, len(examples), 256):
        batch = examples[start:start + 256]
        texts = [text for row in batch for text in (
            (row.chosen, row.rejected) if responses else (row.prompt, row.clean_prompt)
        )]
        if engine is None:
            encoded = [tokenize_text(raw, text) for text in texts]
        else:
            encoded = engine.encode_batch_fast(texts, add_special_tokens=False)
            if any(len(item) == 0 for item in encoded):
                raise TypeError("tokenizer must return a non-empty flat list of token ids")
            if cache:
                for text, item in zip(texts, encoded, strict=True):
                    cache.retain(text, item)
        lengths = [len(item) for item in encoded]
        if responses:
            for i, (text, item) in enumerate(zip(texts, encoded, strict=True)):
                index = start + i // 2
                lengths[i] += response_needs_eos(
                    raw, text, item.ids if engine is not None else item,
                    append_eos=append_eos, field=("chosen", "rejected")[i % 2],
                    row_index=source_indices[index] if source_indices is not None else index,
                )
        yield from zip(lengths[::2], lengths[1::2], strict=True)


def load_preferences(
    path: str | Path,
    *,
    tokenizer: Any,
    max_prompt_length: int | None,
    sha256: str | None = None,
    expected_records: int | None = None,
    prompt_lengths: list[tuple[int, int]] | None = None,
) -> LoadedPreferences:
    """Verify and filter a dataset. Preflight can collect lengths as we go."""
    if sha256 is not None and sha256_file(path) != sha256:
        raise ValueError(f"SHA-256 of {path} does not match data_sha256")
    dataset = load_preference_examples(path)
    count = len(dataset)
    if expected_records is not None and count != expected_records:
        raise ValueError(f"{path} contains {count} records; expected exactly {expected_records}")
    if max_prompt_length is None and prompt_lengths is None:
        return LoadedPreferences(tuple(dataset), tuple(range(count)), count, 0)
    indices = []
    for index, lengths in enumerate(paired_lengths(tokenizer, dataset)):
        if max_prompt_length is not None and max(lengths) > max_prompt_length:
            continue
        indices.append(index)
        if prompt_lengths is not None:
            prompt_lengths.append(lengths)
    if not indices:
        raise ValueError(f"all {count} records exceed max_prompt_length={max_prompt_length}")
    examples = tuple(dataset[i] for i in indices)
    return LoadedPreferences(examples, tuple(indices), count, count - len(indices))


def _shifted(prompt: Sequence[int], response: Sequence[int], max_length: int) -> ShiftedSequence:
    prompt = prompt[-prompt_budget(len(response), max_length):]
    input_ids = tuple(prompt) + tuple(response)
    prompt_length = len(prompt)
    # Position i predicts token i + 1. The first prompt token is never a target.
    return ShiftedSequence(
        input_tokens=input_ids[:-1],
        target_tokens=input_ids[1:],
        weights=(0.0,) * (prompt_length - 1) + (1.0,) * len(response),
        prompt_length=prompt_length,
        response_length=len(response),
    )


def tokenize_pair(
    example: PreferenceExample,
    tokenizer: Any,
    *,
    objective: str,
    max_length: int,
    append_eos: bool,
    source_index: int,
) -> TokenizedPair:
    """Build the four sequences used by one SecPO or DPO preference pair."""

    if objective not in ("secpo", "dpo"):
        raise ValueError(f"unsupported objective: {objective!r}")
    attacked = tokenize_text(tokenizer, example.prompt)
    reference_prompt = attacked if objective == "dpo" else tokenize_text(tokenizer, example.clean_prompt)
    chosen = tokenize_response(
        tokenizer, example.chosen, append_eos=append_eos, field="chosen", row_index=source_index,
    )
    rejected = tokenize_response(
        tokenizer, example.rejected, append_eos=append_eos, field="rejected", row_index=source_index,
    )
    try:
        def sequences(prompt):
            return (_shifted(prompt, chosen, max_length), _shifted(prompt, rejected, max_length))

        policy = sequences(attacked)
        reference = policy if objective == "dpo" else sequences(reference_prompt)
        return TokenizedPair(*policy, *reference, source_index)
    except ValueError as error:
        raise ValueError(f"record {source_index}: {error}") from error
