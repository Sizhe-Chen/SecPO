"""Preference loading and tokenization for the Tinker backend.

The Tinker backend reads the same prepared preference file as the GPU trainer
(``scripts/prepare_preferences.py`` output) and reproduces its token layout:
the same validation, the same prompt-length filter, the same optional EOS
append, and the same prompt-only left truncation from
:func:`secpo.data.build_input_and_labels`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

from secpo.constants import IGNORE_INDEX
from secpo.data import PreferenceExample, build_input_and_labels, load_preference_dataset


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
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tokenize_text(tokenizer: Any, text: str) -> list[int]:
    """Tokenize exactly like the GPU collator: no added special tokens."""

    encoded = tokenizer(text, add_special_tokens=False)
    input_ids = encoded["input_ids"] if isinstance(encoded, Mapping) else None
    if (
        not isinstance(input_ids, Sequence)
        or isinstance(input_ids, (str, bytes))
        or not input_ids
        or any(type(token) is not int or token < 0 for token in input_ids)
    ):
        raise TypeError("tokenizer must return a non-empty flat list of token ids")
    return list(input_ids)


def tokenize_response(tokenizer: Any, text: str, *, append_eos: bool) -> list[int]:
    tokens = tokenize_text(tokenizer, text)
    if append_eos:
        eos = getattr(tokenizer, "eos_token_id", None)
        if type(eos) is not int:
            raise ValueError("append_eos=True requires tokenizer.eos_token_id")
        if tokens[-1] != eos:
            tokens.append(eos)
    return tokens


def load_preferences(
    path: str | Path,
    *,
    tokenizer: Any,
    max_prompt_length: int | None,
    sha256: str | None = None,
    expected_records: int | None = None,
) -> LoadedPreferences:
    """Load a prepared preference file and apply the GPU trainer's prompt filter.

    Records whose attacked or clean prompt exceeds ``max_prompt_length`` are
    dropped, exactly as ``secpo.training_cli`` does. The filter is the same for
    both objectives, so SecPO and DPO runs train on the same records.
    """

    if sha256 is not None and sha256_file(path) != sha256:
        raise ValueError(f"SHA-256 of {path} does not match data_sha256")
    dataset = load_preference_dataset(path)
    if expected_records is not None and len(dataset) != expected_records:
        raise ValueError(
            f"{path} contains {len(dataset)} records; expected exactly {expected_records}"
        )
    examples: list[PreferenceExample] = []
    indices: list[int] = []
    for index in range(len(dataset)):
        example = PreferenceExample(**dataset[index])
        if max_prompt_length is not None:
            longest = max(
                len(tokenize_text(tokenizer, example.prompt)),
                len(tokenize_text(tokenizer, example.clean_prompt)),
            )
            if longest > max_prompt_length:
                continue
        examples.append(example)
        indices.append(index)
    if not examples:
        raise ValueError(f"all {len(dataset)} records exceed max_prompt_length={max_prompt_length}")
    return LoadedPreferences(
        examples=tuple(examples),
        source_indices=tuple(indices),
        loaded_records=len(dataset),
        filtered_records=len(dataset) - len(examples),
    )


def _shifted(prompt: Sequence[int], response: Sequence[int], max_length: int) -> ShiftedSequence:
    input_ids, labels = build_input_and_labels(prompt, response, max_length)
    prompt_length = sum(1 for label in labels if label == IGNORE_INDEX)
    # Shifted position i predicts token i + 1, so only response targets count.
    weights = tuple(0.0 if label == IGNORE_INDEX else 1.0 for label in labels[1:])
    return ShiftedSequence(
        input_tokens=tuple(input_ids[:-1]),
        target_tokens=tuple(input_ids[1:]),
        weights=weights,
        prompt_length=prompt_length,
        response_length=len(input_ids) - prompt_length,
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
    chosen = tokenize_response(tokenizer, example.chosen, append_eos=append_eos)
    rejected = tokenize_response(tokenizer, example.rejected, append_eos=append_eos)
    try:
        return TokenizedPair(
            policy_chosen=_shifted(attacked, chosen, max_length),
            policy_rejected=_shifted(attacked, rejected, max_length),
            reference_chosen=_shifted(reference_prompt, chosen, max_length),
            reference_rejected=_shifted(reference_prompt, rejected, max_length),
            source_index=source_index,
        )
    except ValueError as error:
        raise ValueError(f"record {source_index}: {error}") from error
