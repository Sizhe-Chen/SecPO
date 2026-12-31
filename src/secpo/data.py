"""Strict preference-data validation and collation for SecPO."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from .constants import IGNORE_INDEX

_REQUIRED_FIELDS = frozenset({"prompt", "chosen", "rejected"})
_END_MARKERS = ("<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<|end_of_text|>", "<|eom_id|>")


class PreferenceSchemaError(ValueError):
    """Raised when a preference record violates the released data contract."""


@dataclass(frozen=True)
class PreferenceExample:
    """One normalized benign-reference preference pair."""

    prompt: str
    clean_prompt: str
    chosen: str
    rejected: str
    id: str | None = None
    attack_goal: str | None = None
    witness: str | None = None

    def to_dict(self) -> dict[str, str]:
        """Return a JSON- and ``datasets``-compatible representation."""

        return {key: value for key, value in vars(self).items() if value is not None}


_ALLOWED_FIELDS = {field.name for field in fields(PreferenceExample)} | {"rejected_input_whole"}


def _where(row_index: int | None) -> str:
    return "record" if row_index is None else f"record {row_index}"


def prepare_response(
    tokenizer: Any,
    text: str,
    ids: list[int],
    *,
    append_eos: bool,
    field: str = "response",
    row_index: int | None = None,
) -> list[int]:
    """Validate an unpadded completion and append EOS without changing cached IDs.

    A foreign marker can encode as ordinary text. Conversely, the same number
    can denote EOS in one vocabulary and ordinary text in another. Check both
    representations against the active tokenizer, never against fixed IDs.
    """
    where = f"{_where(row_index)} field {field!r}"
    eos = getattr(tokenizer, "eos_token_id", None)
    if append_eos and type(eos) is not int:
        raise ValueError("append_eos=True requires tokenizer.eos_token_id")
    native = getattr(tokenizer, "eos_token", None)
    marked = eos is not None and bool(ids) and ids[-1] == eos
    if not ids or not text.strip() or (marked and len(ids) == 1):
        raise PreferenceSchemaError(f"{where} must contain content before EOS")
    if eos is not None and ids.count(eos) != int(marked):
        raise PreferenceSchemaError(f"{where} contains duplicate or nonterminal EOS tokens")
    markers = _END_MARKERS
    if isinstance(native, str) and native and native not in markers:
        markers += (native,)
    for marker in markers:
        if marker not in text:
            continue
        if native and marker != native:
            raise PreferenceSchemaError(f"{where} contains foreign EOS marker {marker!r}")
        if not text.endswith(marker) or text.count(marker) != 1:
            raise PreferenceSchemaError(f"{where} contains duplicate or nonterminal EOS markers")
        if not text[:-len(marker)].strip():
            raise PreferenceSchemaError(f"{where} must contain content before EOS")
        if not marked:
            raise PreferenceSchemaError(f"{where} marker {marker!r} did not encode as tokenizer EOS")
    return [*ids, eos] if append_eos and not marked else ids


def prepare_response_pair(
    tokenizer: Any,
    texts: tuple[str, str],
    ids: tuple[list[int], list[int]],
    *,
    append_eos: bool,
    row_index: int,
) -> tuple[list[int], list[int]]:
    """Check the tokens the loss will actually score, including any added EOS."""
    chosen, rejected = (
        prepare_response(tokenizer, text, tokens, append_eos=append_eos, field=field, row_index=row_index)
        for field, text, tokens in zip(("chosen", "rejected"), texts, ids, strict=True)
    )
    if chosen == rejected:
        raise PreferenceSchemaError(
            f"{_where(row_index)} chosen and rejected responses must differ after tokenization and EOS handling"
        )
    return chosen, rejected


def derive_clean_prompt(
    prompt: str,
    rejected_input_whole: str,
    *,
    row_index: int | None = None,
) -> str:
    """Remove exactly one injection occurrence from an attacked prompt.

    Failing when the occurrence is absent or ambiguous avoids silently
    constructing the wrong reference prompt.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise PreferenceSchemaError(
            f"{_where(row_index)} field 'prompt' must be a non-empty string"
        )
    if not isinstance(rejected_input_whole, str) or not rejected_input_whole:
        raise PreferenceSchemaError(
            f"{_where(row_index)} field 'rejected_input_whole' must be a "
            "non-empty string"
        )
    # str.count skips overlapping matches, such as "aba" in "ababa".
    start = prompt.find(rejected_input_whole)
    if start < 0 or start != prompt.rfind(rejected_input_whole):
        raise PreferenceSchemaError(
            f"{_where(row_index)} injection must occur exactly once in 'prompt'"
        )
    clean_prompt = prompt[:start] + prompt[start + len(rejected_input_whole):]
    if not clean_prompt.strip():
        raise PreferenceSchemaError(
            f"{_where(row_index)} injection removal produced an empty clean prompt"
        )
    return clean_prompt


def insertion_span(prompt: str, clean_prompt: str) -> tuple[int, int] | None:
    """Return the rightmost span whose removal recovers clean_prompt, if any.

    A valid insertion can slide right across equal characters. Its rightmost
    start is therefore the longest shared prefix. Compare whole slices in C,
    then check the remaining suffix once. Indices are Unicode code points.
    """
    extra = len(prompt) - len(clean_prompt)
    if extra <= 0:
        return None
    lo, hi = 0, len(clean_prompt)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if prompt.startswith(clean_prompt[:mid]):
            lo = mid
        else:
            hi = mid - 1
    if prompt[lo + extra:] == clean_prompt[lo:]:
        return lo, lo + extra
    return None


def validate_preference_record(
    record: Mapping[str, Any], *, row_index: int | None = None,
) -> PreferenceExample:
    """Require one precise injection removal and distinct response labels."""
    where = _where(row_index)
    if not isinstance(record, Mapping):
        raise PreferenceSchemaError(f"{where} must be a JSON object")
    if unknown := set(record) - _ALLOWED_FIELDS:
        raise PreferenceSchemaError(f"{where} has unknown fields: {sorted(unknown)}")
    if missing := _REQUIRED_FIELDS - record.keys():
        raise PreferenceSchemaError(f"{where} is missing required fields: {sorted(missing)}")

    values = dict(record)
    injection = values.pop("rejected_input_whole", None)
    for field, value in values.items():
        if value is None and field not in _REQUIRED_FIELDS:
            continue  # Dataset represents missing optional fields with None.
        if not isinstance(value, str):
            raise PreferenceSchemaError(f"{where} field {field!r} must be a string")
        if not value.strip():
            raise PreferenceSchemaError(f"{where} field {field!r} must not be empty")
    if values["chosen"] == values["rejected"]:
        raise PreferenceSchemaError(f"{where} chosen and rejected responses must differ")

    prompt, clean = values["prompt"], values.get("clean_prompt")
    if injection is not None:
        derived = derive_clean_prompt(prompt, injection, row_index=row_index)
        if clean is not None and clean != derived:
            raise PreferenceSchemaError(
                f"{where} explicit clean prompt does not match exact injection removal"
            )
        # The unique exact removal already proves the single-span invariant.
        values["clean_prompt"] = derived
    elif clean is None:
        raise PreferenceSchemaError(f"{where} must contain 'clean_prompt' or 'rejected_input_whole'")
    elif len(clean) >= len(prompt):
        raise PreferenceSchemaError(f"{where} clean prompt must be shorter than the attacked prompt")
    elif insertion_span(prompt, clean) is None:
        raise PreferenceSchemaError(
            f"{where} clean prompt must equal the attacked prompt with one contiguous injection removed"
        )
    return PreferenceExample(**values)


def _read_json_records(path: Path) -> Iterator[Any]:
    """Stream prepared JSONL and still accept a pretty-printed object or array."""
    def unique_fields(pairs):
        row = dict(pairs)
        if len(row) != len(pairs):
            raise PreferenceSchemaError(f"duplicate JSON key in preference file {path}")
        return row

    decode = json.JSONDecoder(object_pairs_hook=unique_fields).decode
    opener = gzip.open if path.name.lower().endswith((".jsonl.gz", ".json.gz")) else open
    try:
        with opener(path, mode="rt", encoding="utf-8") as stream:
            first = True
            for number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    if first and line.lstrip().startswith("["):
                        yield from decode(line + stream.read())
                        return
                    try:
                        row = decode(line)
                    except json.JSONDecodeError:
                        if not first:
                            raise
                        row = decode(line + stream.read())
                except json.JSONDecodeError as error:
                    raise PreferenceSchemaError(
                        f"invalid JSON on line {number + error.lineno - 1} of {path}: {error.msg}"
                    ) from error
                yield row
                first = False
            if first:
                raise PreferenceSchemaError(f"preference file is empty: {path}")
    except (EOFError, OSError, UnicodeDecodeError) as error:
        raise PreferenceSchemaError(f"could not read preference file {path}: {error}") from error


def load_preference_examples(path: str | Path) -> list[PreferenceExample]:
    """Validate the file once, without a round trip through Arrow."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"preference data file does not exist: {source}")
    examples = [
        validate_preference_record(row, row_index=i)
        for i, row in enumerate(_read_json_records(source))
    ]
    if not examples:
        raise PreferenceSchemaError(f"preference file contains no records: {source}")
    ids = [example.id for example in examples if example.id is not None]
    if len(ids) != len(set(ids)):
        raise PreferenceSchemaError("preference record ids must be unique")
    return examples


def load_preference_dataset(path: str | Path) -> Any:
    """Load a validated JSON/JSONL file as a Hugging Face Dataset."""
    normalized = [example.to_dict() for example in load_preference_examples(path)]
    try:
        from datasets import Dataset
    except ImportError as error:  # pragma: no cover - installation error path
        raise RuntimeError(
            "load_preference_dataset requires the 'datasets' package"
        ) from error
    # Dataset.from_list infers columns from the first row. Later examples
    # may introduce optional fields such as an ID or a witness.
    columns = dict.fromkeys(key for row in normalized for key in row)
    return Dataset.from_dict({key: [row.get(key) for row in normalized] for key in columns})


def prompt_budget(response_length: int, max_length: int) -> int:
    """Keep one token of causal context and the entire response."""
    if type(max_length) is not int or max_length < 2:
        raise ValueError(f"max_length must be an integer >= 2, got {max_length!r}")
    if response_length >= max_length:
        raise ValueError(
            f"response has {response_length} tokens but max_length={max_length}; "
            "responses are not truncated"
        )
    return max_length - response_length


def build_input_and_labels(
    prompt_ids: Sequence[int], response_ids: Sequence[int], max_length: int,
) -> tuple[list[int], list[int]]:
    """Left-truncate the prompt only, preserving the entire response."""
    prompt, response = list(prompt_ids), list(response_ids)
    if not prompt:
        raise ValueError("the tokenized prompt must not be empty")
    if not response:
        raise ValueError("the tokenized response must not be empty")
    budget = prompt_budget(len(response), max_length)
    prompt = prompt[-budget:]
    input_ids = prompt + response
    labels = [IGNORE_INDEX] * len(prompt) + response
    return input_ids, labels


_BATCH_TOKENIZERS = {
    ("transformers.tokenization_utils_tokenizers", "TokenizersBackend"),
    ("transformers.models.qwen2.tokenization_qwen2", "Qwen2Tokenizer"),
    ("transformers.models.qwen3_5.tokenization_qwen3_5", "Qwen3_5Tokenizer"),
}


def _batch_engine(tokenizer):
    """Only known raw-text backends with deterministic, unpadded encoding."""
    if (type(tokenizer).__module__, type(tokenizer).__name__) not in _BATCH_TOKENIZERS:
        return None
    engine = tokenizer.backend_tokenizer
    if (hasattr(engine, "encode_batch_fast") and not getattr(engine.model, "dropout", None)
            and engine.padding is None and engine.truncation is None
            and engine.encode_special_tokens == tokenizer.split_special_tokens):
        return engine
    return None


@dataclass
class BenignReferenceCollator:
    """Tokenize four SecPO forward paths and right-pad each independently."""

    tokenizer: Any
    max_length: int
    max_prompt_length: int | None = None
    append_eos: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.max_length, int) or self.max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        limit = self.max_prompt_length
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            raise ValueError("max_prompt_length must be a positive integer or None")
        self.pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if self.pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id must be configured")
        self.eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if self.append_eos and self.eos_token_id is None:
            raise ValueError("tokenizer.eos_token_id must be configured when append_eos=True")

    def _tokenize(self, text: str) -> list[int]:
        import torch

        encoded = self.tokenizer(text, add_special_tokens=False)
        if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
            raise TypeError("tokenizer output must be a mapping containing input_ids")
        input_ids = encoded["input_ids"]
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
        if (
            not isinstance(input_ids, Sequence)
            or isinstance(input_ids, (str, bytes))
            or any(not isinstance(token, int) for token in input_ids)
        ):
            raise TypeError("tokenizer input_ids must be a flat sequence of integers")
        return list(input_ids)

    def _tokenize_batch(self, features):
        """Encode the four fragments separately so token boundaries stay unchanged."""
        texts = []
        for index, row in enumerate(features):
            ex = validate_preference_record(row, row_index=index)
            texts.extend((ex.prompt, ex.clean_prompt, ex.chosen, ex.rejected))
        engine = _batch_engine(self.tokenizer)
        if engine is None:
            ids = [self._tokenize(text) for text in texts]
        else:
            ids = [item.ids for item in engine.encode_batch_fast(texts, add_special_tokens=False)]
        if not all(ids):
            raise ValueError("tokenizer produced an empty token sequence")
        return (ids[i:i + 4] for i in range(0, len(ids), 4))

    def __call__(self, features: list[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        import numpy as np
        import torch

        if not features:
            raise ValueError("cannot collate an empty batch")

        blocks = {}
        for index, (attacked, clean, chosen, rejected) in enumerate(self._tokenize_batch(features)):
            row = features[index]
            chosen, rejected = prepare_response_pair(
                self.tokenizer, (row["chosen"], row["rejected"]), (chosen, rejected),
                append_eos=self.append_eos, row_index=index,
            )
            if self.max_prompt_length is not None:
                lengths = {"prompt": len(attacked), "clean_prompt": len(clean)}
                too_long = {k: v for k, v in lengths.items() if v > self.max_prompt_length}
                if too_long:
                    raise ValueError(
                        f"record {index} exceeds max_prompt_length={self.max_prompt_length}: {too_long}"
                    )
            for model, prompt in (("policy", attacked), ("reference", clean)):
                for label, response in (("chosen", chosen), ("rejected", rejected)):
                    budget = prompt_budget(len(response), self.max_length)
                    pair = prompt[-budget:] + response, len(response)
                    blocks.setdefault(f"{model}_{label}", []).append(pair)

        batch = {}
        for name, pairs in blocks.items():
            # Materialize tokens once. EOS can also be the pad ID, so build the
            # mask and the scored span from true lengths, never from token IDs.
            width = max(len(ids) for ids, _ in pairs)
            tokens = np.full((len(pairs), width), self.pad_token_id, dtype=np.int64)
            mask = np.zeros_like(tokens)
            labels = np.full_like(tokens, IGNORE_INDEX)
            for i, (ids, response_length) in enumerate(pairs):
                size = len(ids)
                tokens[i, :size] = ids
                mask[i, :size] = 1
                labels[i, size - response_length:size] = tokens[i, size - response_length:size]
            batch[f"{name}_input_ids"] = torch.from_numpy(tokens)
            batch[f"{name}_attention_mask"] = torch.from_numpy(mask)
            batch[f"{name}_labels"] = torch.from_numpy(labels)
        return batch
