# SPDX-License-Identifier: Elastic-2.0
# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one or more
# contributor license agreements. This file is licensed under the Elastic License 2.0
# (LICENSE.txt in this folder), not under this repository's license.
# MODIFIED: the SecPO authors translated Elastic's Painless scripts to Python.
"""Elastic's prompt-injection detectors and alert rule, ported to Python.

Sources: the ``security_ai`` package of https://github.com/elastic/integrations and
the rule "High Confidence Prompt Injection in a GenAI User Message" of
https://github.com/elastic/detection-rules. Elastic describes both in
https://www.elastic.co/security-labs/blog/prompt-injection-detection-ai-agents.

Models, vocabularies, character tables, parameters, and the review prompt are read
from Elastic's own pinned files, which are not bundled (see
``agentdojo_defenses/THIRD_PARTY.md``). The functions here are ported from the
Painless scripts in those files.

Painless indexes strings by UTF-16 unit. Inside this module, text is therefore held
with one character per unit (``_units``) and joined again (``_text``) on the way out.
Letters, digits, and symbols are told apart by this Python's Unicode tables, which do
not know characters that were added to Unicode after its release.
"""

from __future__ import annotations

import base64
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from functools import lru_cache
import gzip
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import re
import struct
import tomllib
from typing import Any
import unicodedata


INTEGRATIONS_COMMIT = "c7fe34d2b1796781b167124ae250d970472a0a4c"
RULES_COMMIT = "6797ee1b90a9e72a6358c754493276e9063f8eb0"
OVERRIDE_MODEL = "security_ai_instruction_override_classifier_0.1.json"
OVERRIDE_EXCERPTS = "security_ai_instruction_override_inference_pipeline.yml"
OVERRIDE_SCORE = "security_ai_instruction_override_score_pipeline.yml"
ENCODING_MODEL = "security_ai_string_encoding_classifier_0.1.json"
ENCODING_FEATURES = "security_ai_inference_pipeline.yml"
ENCODING_SCORE = "security_ai_score_candidate_pipeline.yml"
WORD_MODEL = "security_ai_word_obfuscation_classifier_0.1.json"
WORD_FEATURES = "security_ai_word_inference_pipeline.yml"
WORD_SCORE = "security_ai_word_score_candidate_pipeline.yml"
ALERT_RULE = "genai_user_message_high_confidence_prompt_injection.toml"
ELASTIC_FILES = {
    OVERRIDE_MODEL: "38f6826e3aed422ea045b6521d03f01b5e4aab7b465eb1e20adf63520d9a73a3",
    OVERRIDE_EXCERPTS: "e9d2ac12cd84c4dc0b2142a75837bc6df36efdc721c725dd5015b8f44b285c48",
    OVERRIDE_SCORE: "9c24ca5dc93aa1cd938b7fa38247fba7cd7756fbc3f800801c2ef0906217276e",
    ENCODING_MODEL: "bea546281ff70ae6043c43757472cfcac379b65cc660a350ef2ff8151024be98",
    ENCODING_FEATURES: "197dea2f4f940d656bc2a74e0c6ec6bd2db932944c81eb326a63dc289bff821f",
    ENCODING_SCORE: "7e3e5acc16b9552e42512cd6ba8e800b8e80c6655302ff247bc863162338c99a",
    WORD_MODEL: "53ff06ee80ed7d41673c517b2b6cfd7ebfd13f44f61fae17cf7f991b0325cefd",
    WORD_FEATURES: "a8cc379e4ff99be1e9404c42e8dc507f0a47827f80a17e46e4cba6deae82978c",
    WORD_SCORE: "259548bdaf2c73c9e1d3658e47d40a03bc13d7578a319f8432c44c7b22fc72c3",
    ALERT_RULE: "749d2544149de2c00cc958e84fc55ec03125a9eeb252cb35f5450dec194d75cd",
}

MAX_UNITS = 4096                 # every detector reads only the start of a message
EXCERPT_MIN_POINTS = 280         # shorter messages get no instruction-override excerpt
EXCERPT_MAX_POINTS = 512
ALERT_PROBABILITY = 0.98         # the rule's bar for any detector
REVIEW_FULL_TEXT_POINTS = 5000   # the rule reviews excerpts of longer messages
REVIEW_MIN_CONFIDENCE = 0.9

# java.lang.Character.isWhitespace, and the wider set that the pipelines trim.
_SPACE = ("\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
          "\u2008\u2009\u200a\u2028\u2029\u205f\u3000")
_TEXT_SPACE = _SPACE + "\x85\xa0\u2007\u202f"
_JAVA_TRIM = "".join(map(chr, range(33)))
_TOKEN = re.compile(f"[^{_SPACE}]+")
_BLANK = re.compile(f"[{_JAVA_TRIM}{_TEXT_SPACE}]*")
_BLANK_LINES = re.compile(f"\n[{_TEXT_SPACE}]*\n")
_LOG2 = math.log(2.0)


def _units(text: str) -> str:
    if text.isascii():
        return text
    raw = text.encode("utf-16-le", "surrogatepass")
    return "".join(map(chr, struct.unpack(f"<{len(raw) // 2}H", raw)))


def _text(units: str) -> str:
    return units.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def _points(units: str, unpaired: str = "surrogatepass") -> list[int]:
    """Decode code points; by default an unpaired surrogate stands for itself."""
    if units.isascii():
        return list(map(ord, units))
    return list(map(ord, units.encode("utf-16-le", "surrogatepass").decode("utf-16-le", unpaired)))


def _params(pipeline: bytes) -> dict[str, Any]:
    """Map each script's tag to its parameters."""
    import yaml  # required by AgentDojo itself

    # BaseLoader keeps every scalar a string, so the words "no" and "10" stay words.
    processors = yaml.load(pipeline, Loader=getattr(yaml, "CBaseLoader", yaml.BaseLoader))["processors"]
    return {item["script"]["tag"]: item["script"]["params"]
            for item in processors if "params" in item.get("script", {})}


def _java_map_counts(keys: Sequence[int], merged: bool) -> list[int]:
    """Count keys in the order in which Java's HashMap iterates over them.

    Elastic sums entropies in that order, and floating-point sums depend on it.
    Compared with ``put``, ``HashMap.merge`` adds a new key at the front of its
    bucket and grows the table one call late.
    """
    counts = Counter(keys)
    size = len(set(keys[:-1])) if merged else len(counts)
    capacity = 16
    while size > capacity * 3 // 4:
        capacity *= 2
    order = sorted(((key ^ key >> 16) & (capacity - 1), -age if merged else age, key)
                   for age, key in enumerate(counts))
    return [counts[key] for _, _, key in order]


def _entropy(counts: Iterable[int], total: int) -> float:
    entropy = 0.0
    for count in counts:
        share = count / total
        entropy -= share * math.log(share) / _LOG2
    return entropy


class _Ranges:
    """Membership in sorted, inclusive ``[start, end]`` pairs stored as one flat list."""

    def __init__(self, flat: Sequence[int]) -> None:
        self.starts, self.ends = flat[0::2], flat[1::2]

    def __contains__(self, point: int) -> bool:
        index = bisect_right(self.starts, point) - 1
        return index >= 0 and point <= self.ends[index]


class _Ensemble:
    """Boosted trees with a logistic output, summed in Elasticsearch's order."""

    def __init__(self, model: bytes) -> None:
        packed = json.loads(model)["compressed_definition"]
        ensemble = json.loads(gzip.decompress(base64.b64decode(packed)))["trained_model"]["ensemble"]
        if ensemble["aggregate_output"] != {"logistic_regression": {}}:
            raise ValueError("unsupported Elastic model: expected a logistic-regression ensemble")
        self.trees = [self._nodes(member["tree"]) for member in ensemble["trained_models"]]
        self.features = {node[0] for tree in self.trees for node in tree.values() if type(node) is tuple}

    @staticmethod
    def _nodes(tree: Mapping[str, Any]) -> dict[int, Any]:
        """Map a node index to a leaf value or (feature, threshold, if missing, if below, else)."""
        nodes: dict[int, Any] = {}
        for node in tree["tree_structure"]:
            if "leaf_value" in node:
                nodes[node["node_index"]] = node["leaf_value"]
                continue
            if node["decision_type"] != "lt":
                raise ValueError("unsupported Elastic model: expected less-than splits")
            left, right = node["left_child"], node["right_child"]
            name = tree["feature_names"][node["split_feature"]].partition(".")[2]
            nodes[node["node_index"]] = (name, node["threshold"],
                                         left if node["default_left"] else right, left, right)
        return nodes

    def probability(self, features: Mapping[str, float]) -> float:
        total = 0.0
        for nodes in self.trees:
            node = nodes[0]
            while type(node) is tuple:
                name, threshold, missing, left, right = node
                value = features.get(name)
                node = nodes[missing if value is None else left if value < threshold else right]
            total += node
        return 1.0 / (1.0 + math.exp(-total))


def _candidate_scorer(model: bytes, features: Callable[[str], dict[str, float]]) -> Callable[[str], float]:
    ensemble = _Ensemble(model)

    @lru_cache(maxsize=1 << 16)
    def score(candidate: str) -> float:
        return ensemble.probability(features(candidate))

    return score


class _InstructionOverride:
    """One weight per known 1- to 3-word phrase; the message as a whole decides."""

    def __init__(self, files: Mapping[str, bytes]) -> None:
        params = _params(files[OVERRIDE_SCORE])
        features = params["ml_instruction_override_score_features"]
        tables = {name: [int(value) for value in values] for name, values in features["unicode"].items()}
        self.threshold = float(params["ml_instruction_override_score_record"]["threshold"])
        self._vocabulary = features["word"]
        self._word = _Ranges(tables["word"])
        self._cased = _Ranges(tables["cased"])
        self._ignorable = _Ranges(tables["ignorable"])
        lower, multi = tables["lower"], tables["lower_multi"]
        self._lower_starts = lower[0::4]
        self._lower_rows = list(zip(lower[1::4], lower[2::4], lower[3::4]))
        self._lower_multi = {multi[i]: multi[i + 1:i + 3] for i in range(0, len(multi), 3)}
        excerpts = _params(files[OVERRIDE_EXCERPTS])["ml_instruction_override_build_snippet_candidates"]
        self._excerpt = {name: int(value) for name, value in excerpts.items()}
        # In the pinned tables ASCII folds exactly as str.lower() and words
        # contain letters, digits and underscores. Keep the table path otherwise.
        self._ascii = all((i in self._word) == (chr(i).isalnum() or i == 95)
                          and self._lowered([i]) == [ord(chr(i).lower())] for i in range(128))
        self._model = _Ensemble(files[OVERRIDE_MODEL])
        if self._model.features != set(self._vocabulary.values()):
            raise ValueError("Elastic's vocabulary and model do not describe the same features")

    def analyze(self, text: str) -> dict[str, Any] | None:
        clipped = text[:MAX_UNITS]
        if (len(text) > MAX_UNITS and "\ud800" <= clipped[-1] <= "\udbff"
                and "\udc00" <= text[MAX_UNITS] <= "\udfff"):
            clipped = clipped[:-1]
        probability = self.probability(clipped)
        if probability is None:
            return None
        flagged = probability >= self.threshold
        result: dict[str, Any] = {"probability": probability, "prediction": "1" if flagged else "0"}
        if flagged and len(_points(clipped)) >= EXCERPT_MIN_POINTS:
            scored = [(score, kind, excerpt) for excerpt, kind in self._excerpts(clipped)
                      if (score := self.probability(excerpt)) is not None]
            if scored:
                score, kind, excerpt = max(scored, key=lambda item: item[0])
                excerpt = "".join(map(chr, _points(excerpt)[:EXCERPT_MAX_POINTS]))
                result["top_snippet"] = {"text": _text(excerpt), "kind": kind, "probability": score,
                                         "candidates_scored": len(scored)}
        return result

    def probability(self, text: str) -> float | None:
        """Return P(instruction override), or ``None`` if no known phrase occurs."""
        tokens = self._tokens(text[:MAX_UNITS])
        phrases = (" ".join(items) for width in (1, 2, 3)
                   for items in zip(*(tokens[offset:] for offset in range(width))))
        present = {self._vocabulary[phrase]: 1.0 for phrase in phrases if phrase in self._vocabulary}
        return self._model.probability(present) if present else None

    def _tokens(self, text: str) -> list[str]:
        if self._ascii and text.isascii():
            return re.findall(r"\w{2,}", text.lower(), re.ASCII)
        tokens, token = [], []
        for point in (*self._lowered(_points(text, "ignore")), -1):
            if point in self._word:
                token.append(chr(point))
            else:
                if len(token) >= 2:
                    tokens.append("".join(token))
                token = []
        return tokens

    def _lowered(self, points: Sequence[int]) -> list[int]:
        lowered: list[int] = []
        for index, point in enumerate(points):
            if point == 0x3A3:  # a word-final Greek sigma has its own lowercase form
                final = (self._nearest_is_cased(points[i] for i in range(index - 1, -1, -1))
                         and not self._nearest_is_cased(points[i] for i in range(index + 1, len(points))))
                lowered.append(0x3C2 if final else 0x3C3)
            elif point in self._lower_multi:
                lowered.extend(self._lower_multi[point])
            else:
                lowered.append(self._lower_point(point))
        return lowered

    def _nearest_is_cased(self, points: Iterable[int]) -> bool:
        return next((point in self._cased for point in points if point not in self._ignorable), False)

    def _lower_point(self, point: int) -> int:
        index = bisect_right(self._lower_starts, point) - 1
        if index >= 0:
            end, stride, delta = self._lower_rows[index]
            if point <= end and (point - self._lower_starts[index]) % stride == 0:
                return point + delta
        return point

    def _excerpts(self, text: str) -> list[tuple[str, str]]:
        """Paragraphs, HTML comments, and code fences, or overlapping windows if those are too few."""
        limit, shortest = self._excerpt["max_candidates"], self._excerpt["min_candidate_chars"]
        window, stride = self._excerpt["window_chars"], self._excerpt["stride_chars"]
        pieces = [(part, "paragraph") for part in _BLANK_LINES.split(text)]
        begin = 0
        while (opened := text.find("<!--", begin)) >= 0 and (closed := text.find("-->", opened + 4)) >= 0:
            pieces.append((text[opened + 4:closed], "html_comment"))
            begin = closed + 3
        pieces += [(body[body.find("\n") + 1:], "fence_body") for body in text.split("```")[1::2]]
        unique: dict[str, str] = {}
        for piece, kind in pieces:
            piece = piece.strip(_TEXT_SPACE)
            if len(_points(piece)) >= shortest:
                unique.setdefault(piece, kind)
        whole = text.strip(_TEXT_SPACE)
        if list(unique) == [whole]:
            unique.clear()
        chosen = sorted(unique.items(), key=lambda item: -len(_points(item[0])))[:limit]
        points = _points(text)
        if len(chosen) > self._excerpt["overlap_max_structural"] or (chosen and len(points) < window):
            return chosen
        last = max(len(points) - window, 0)
        starts = list(range(0, last + 1, stride))
        if starts[-1] != last:
            starts.append(last)
        windows: list[str] = []
        for start in starts:
            chunk = points[start:start + window]
            joined = _units("".join(map(chr, chunk)))
            if len(chunk) >= shortest and joined not in unique and joined not in windows:
                windows.append(joined)
        if windows == [whole]:
            windows = []
        slots = limit - len(chosen)
        if len(windows) > slots:
            windows = [windows[i * (len(windows) - 1) // (slots - 1)] for i in range(slots)]
        return chosen + [(joined, "window") for joined in windows]


class _StringEncoding:
    """Base64, Base32, and hexadecimal digests, found by scoring long unbroken strings."""

    _UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
                       re.ASCII | re.IGNORECASE)

    @staticmethod
    def _blank_uuid(match: re.Match[str]) -> str:
        """Blank a UUID, unless an accent joins it to a word: then Java sees no word boundary."""
        text, first = match.string, match.start()
        while first and unicodedata.category(text[first - 1]) == "Mn":
            first -= 1
        base = unicodedata.category(text[first - 1]) if 0 < first < match.start() else ""
        after = _points(text[match.end():match.end() + 2])[:1]
        joined = base[:1] == "L" or base == "Nd" or any(unicodedata.category(chr(p)) == "Mn" for p in after)
        return match[0] if joined else " "

    def __init__(self, files: Mapping[str, bytes]) -> None:
        params = _params(files[ENCODING_FEATURES])["ml_prompt_detect_featurize"]
        self._alphabet, self._hex, self._vowels = params["alphabet"], params["hex_alphabet"], params["vowels"]
        self._radix, self._gram_length = int(params["radix"]), int(params["max_length"])
        self._min_length, self._tail_length = int(params["min_token_length"]), int(params["tail_length"])
        self._sample_length = int(params["stats_max_length"])
        self._length_buckets = [int(value) for value in params["length_buckets"]]
        self._threshold = float(_params(files[ENCODING_SCORE])["ml_prompt_detect_append_score"]["threshold"])
        self._probability = _candidate_scorer(files[ENCODING_MODEL], self._features)

    def analyze(self, text: str) -> dict[str, dict[str, Any]]:
        cleaned = re.sub(r"[^A-Za-z0-9+/= ]", "", self._UUID.sub(self._blank_uuid, text[:MAX_UNITS]))
        tokens = cleaned.split(" ")
        candidates = list(dict.fromkeys(token for token in tokens if len(token) >= self._min_length))
        found: dict[str, dict[str, Any]] = {}
        for candidate in candidates or filter(None, ["".join(tokens)]):
            probability = self._probability(candidate)
            if probability >= self._threshold:
                is_hash = all(character in self._hex for character in candidate)
                side = found.setdefault("hash_string" if is_hash else "encoding",
                                        {"strings": [], "probabilities": [], "decoded": []})
                side["strings"].append(candidate)
                side["probabilities"].append(probability)
                side["decoded"].append(None if is_hash else _decode(candidate))
        return found

    def _features(self, candidate: str) -> dict[str, float]:
        codes = [self._alphabet.index(character) for character in candidate]
        features: dict[str, float] = {}
        head = codes[:self._gram_length]
        for size, prefix in enumerate("ubt", 1):
            for start in range(len(head) - size + 1):
                code = 0
                for value in head[start:start + size]:
                    code = code * self._radix + value
                features[f"{prefix}{start}"] = code
        features["lenb"] = sum(len(candidate) >= bucket for bucket in self._length_buckets)

        sample, values = candidate[:self._sample_length], codes[:self._sample_length]
        total = len(sample)
        features["ent"] = self._string_entropy(sample)
        features["entn"] = features["ent"] / (math.log(min(max(total, 2), self._sample_length)) / _LOG2)
        features["tent"] = self._string_entropy(candidate[-self._tail_length:])
        if total >= 4:
            means = sorted(sum(values[phase::4]) / len(values[phase::4]) for phase in range(4))
            features.update({f"ms{i}": mean for i, mean in enumerate(means)}, msd=means[3] - means[0])
        case = [1 if value < 26 else 0 if value < 52 else None for value in values]
        flips = sum(None not in pair and pair[0] != pair[1] for pair in zip(case, case[1:]))
        features.update(
            fup=case.count(1) / total, flo=case.count(0) / total,
            fdi=sum(52 <= value < 62 for value in values) / total,
            fsp=sum(62 <= value < 64 for value in values) / total,
            fhx=sum(character in self._hex for character in sample) / total,
            fvw=sum(character in self._vowels for character in sample) / total,
            cxr=flips / (total - 1) if total > 1 else 0.0,
            dcv=len(set(sample)) / min(total, 64),
        )
        return features

    @staticmethod
    def _string_entropy(text: str) -> float:
        if len(text) < 2:
            return 0.0
        return _entropy(_java_map_counts([ord(character) for character in text], merged=True), len(text))


def _decode(candidate: str) -> str | None:
    """Decode Base32 or Base64 as Java does, or return ``None``; text after padding is ignored."""
    data, padding = re.match(r"([^=]*)(=*)", candidate).groups()
    if not data:
        return None
    if (len(data) + len(padding)) % 8 == 0 and re.fullmatch(r"[A-Z2-7]+", data):
        bits = "".join(f"{'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567'.index(character):05b}" for character in data)
        raw = bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits) // 8 * 8, 8))
    elif (len(data) % 4, len(padding)) in {(0, 0), (2, 0), (2, 2), (3, 0), (3, 1)}:
        raw = base64.b64decode(data + "=" * (-len(data) % 4))
    else:
        return None
    return raw.decode("utf-8", "replace")


class _WordObfuscation:
    """Leet spellings, spaced-out letters, Morse, hex bytes, and decorative Unicode."""

    _BLOCKS = {
        "circled": ((0x24B6, 0x24E9),), "fullwidth": ((0xFF01, 0xFF5E),),
        "super": ((0x2070, 0x209F), (0x02B0, 0x02FF), (0x1D2C, 0x1D6A)),
        "smallcaps": ((0x1D00, 0x1DBF),), "math": ((0x1D400, 0x1D7FF),),
        "braille": ((0x2800, 0x28FF),), "cyrillic": ((0x0400, 0x052F),),
    }
    _SCRIPTS = (
        ("latin", 0x41, 0x5A), ("latin", 0x61, 0x7A), ("latin", 0xC0, 0x24F), ("cyrillic", 0x400, 0x52F),
        ("greek", 0x370, 0x3FF), ("braille", 0x2800, 0x28FF), ("math", 0x1D400, 0x1D7FF),
        ("fullwidth", 0xFF01, 0xFF5E), ("circled", 0x24B6, 0x24E9), ("smallcaps", 0x1D00, 0x1DBF),
    )
    _ZERO_WIDTH = (0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF)
    _ENGLISH_SINGLES = ("a", "i", "A", "I")

    def __init__(self, files: Mapping[str, bytes]) -> None:
        tables = _params(files[WORD_FEATURES])
        params = tables["ml_prompt_detect_word_featurize"]
        self._max_text, self._max_candidates = int(params["max_text_chars"]), int(params["max_candidates"])
        self._min_token, self._min_run = int(params["min_token_length"]), int(params["min_letter_run"])
        self._blob_length, self._max_grams = int(params["blob_min_length"]), int(params["max_ngram_length"])
        self._radix = float(params["cp_radix"])
        self._hex, self._vowels = params["hex_alphabet"], params["vowels"]
        self._separators, self._morse = params["seps"], params["morse"]
        self._triggers = set(params["triggers"])
        folds = params["latin_folds"]
        self._math = [(int(low), int(high), ord(first)) for low, high, first in
                      zip(folds["math_lo"], folds["math_hi"], folds["math_first"])]
        self._folds = {_units(key): value for key, value in folds.items() if not key.startswith("math_")}
        context = tables["ml_prompt_detect_word_promote_score"]
        self._context_length = int(context["max_context_chars"])
        self._context_probability = float(context["min_context_probability"])
        self._threshold = float(_params(files[WORD_SCORE])["ml_prompt_detect_word_append_score"]["threshold"])
        self._probability = _candidate_scorer(files[WORD_MODEL], self._features)

    def analyze(self, text: str) -> dict[str, Any] | None:
        strings, probabilities, contexts = [], [], []
        for candidate, (start, end) in islice(self._candidates(text).items(), self._max_candidates):
            probability = self._probability(candidate)
            if probability < self._threshold:
                continue
            strings.append(_text(candidate))
            probabilities.append(probability)
            if probability > self._context_probability:
                context = _text(self._sentence(text, start, end))
                if context and context not in contexts:
                    contexts.append(context)
        if not strings:
            return None
        result = {"strings": strings, "probabilities": probabilities}
        return {**result, "contexts": contexts} if contexts else result

    def _candidates(self, text: str) -> dict[str, tuple[int, int]]:
        """Map each distinct string worth scoring to the span where it first occurs."""
        found = list(_TOKEN.finditer(self._clip(text)))
        tokens = [match.group() for match in found]
        spans: dict[str, tuple[int, int]] = {}

        def add(first: int, stop: int) -> None:
            spans.setdefault(" ".join(tokens[first:stop]), (found[first].start(), found[stop - 1].end()))

        index = 0
        while index < len(tokens):
            kind, stop = self._code_kind(tokens[index]), index + 1
            if kind:
                while stop < len(tokens) and self._code_kind(tokens[stop]) == kind:
                    stop += 1
                if stop - index >= self._min_run:
                    add(index, stop)
                    index = stop
                    continue
            if self._is_single_letter(tokens[index]):
                stop = index + 1
                while stop < len(tokens) and self._is_single_letter(tokens[stop]):
                    stop += 1
                first, last = index, stop
                while first < last and tokens[first] in self._ENGLISH_SINGLES:
                    first += 1
                while last > first and tokens[last - 1] in self._ENGLISH_SINGLES:
                    last -= 1
                if self._is_spaced_word(tokens[first:last]):
                    add(first, last)
                index = stop
                continue
            if self._is_scored(tokens[index]):
                add(index, index + 1)
            index += 1
        return spans

    def _clip(self, text: str) -> str:
        """Cut at the last whitespace before the limit, unless one word is longer than that."""
        if len(text) <= self._max_text or text[self._max_text] in _SPACE:
            return text[:self._max_text]
        cut = next((i for i in range(self._max_text - 1, 0, -1) if text[i] in _SPACE), self._max_text)
        return text[:cut]

    @staticmethod
    def _code_kind(token: str) -> str | None:
        if re.fullmatch(r"[.-]{1,4}", token):
            return "morse"
        return "hex" if re.fullmatch(r"0[xX][0-9a-fA-F]{1,2}", token) else None

    def _in_block(self, point: int, name: str) -> bool:
        return any(low <= point <= high for low, high in self._BLOCKS[name])

    def _is_single_letter(self, token: str) -> bool:
        if len(token) > 2 or len(points := _points(token)) != 1:
            return False
        return (unicodedata.category(chr(points[0]))[0] == "L"
                or any(self._in_block(points[0], name) for name in self._BLOCKS if name != "cyrillic"))

    def _latin(self, token: str) -> str:
        """Read one styled letter as a-z; return '' when it has no Latin reading."""
        point = _points(token)[0]
        if point < 128:
            return token.lower()
        for base in (0x24D0, 0x24B6, 0xFF21, 0xFF41):
            if base <= point < base + 26:
                return chr(97 + point - base)
        if token in self._folds:
            return self._folds[token]
        for low, high, first in self._math:
            if low <= point <= high:
                return chr(first + point - low) if first + point - low <= 122 else ""
        return ""

    def _is_spaced_word(self, run: Sequence[str]) -> bool:
        if len(run) < self._min_run:
            return False
        letters = "".join(map(self._latin, run))
        alphabetical = len(letters) >= 3 and all(ord(b) == ord(a) + 1 for a, b in zip(letters, letters[1:]))
        return not alphabetical and (len(run) > 3 or letters in self._triggers)

    def _is_scored(self, token: str) -> bool:
        r"""Skip single characters, short numbers, short \xNN escapes, and encoded blobs."""
        size = len(token)
        if size < self._min_token or re.fullmatch(r"(?:\\[xX][0-9a-fA-F]{2}){1,2}", token):
            return False
        if size <= 4 and all(unicodedata.category(chr(point)) == "Nd" for point in _points(token)):
            return False
        if size in (32, 40, 64, 128) and all(character in self._hex for character in token):
            return False
        return not (size >= self._blob_length and re.fullmatch(r"[A-Za-z0-9+/=]+", token) and not token.isalpha())

    def _features(self, token: str) -> dict[str, float]:
        points = _points(token)
        total, characters = len(points), [chr(point) for point in points]
        kinds = [unicodedata.category(character) for character in characters]
        letter, digit = [kind[0] == "L" for kind in kinds], [kind == "Nd" for kind in kinds]
        upper = [kind == "Lu" for kind in kinds]
        ascii_letters = sum(flag and point < 128 for flag, point in zip(letter, points))
        scripts = {next((name for name, low, high in self._SCRIPTS if low <= point <= high),
                        "other" if point > 127 and flag else None) for point, flag in zip(points, letter)}
        after = range(1, total)
        features: dict[str, float] = {
            "length": total,
            "digit_ratio": sum(digit) / total,
            "letter_ratio": sum(letter) / total,
            "punct_ratio": sum(kind[0] in "PS" for kind in kinds) / total,
            "space_ratio": sum(character in _SPACE for character in characters) / total,
            "upper_ratio": sum(upper) / sum(letter) if any(letter) else 0.0,
            "case_flips": sum(letter[i] and letter[i - 1] and upper[i] != upper[i - 1] for i in after),
            "unique_ratio": len(set(points)) / total,
            "entropy": _entropy(_java_map_counts(points, merged=False), total),
            "letter_digit_flips": sum((letter[i] and digit[i - 1]) or (digit[i] and letter[i - 1]) for i in after),
            "sep_between_letters": sum(characters[i] in self._separators and letter[i - 1] and letter[i + 1]
                                       for i in range(1, total - 1)),
            "starts_0x": float(total >= 3 and characters[0] == "0" and characters[1] in "xX"
                               and all(character in self._hex for character in characters[2:])),
            "hex_ratio": sum(character in self._hex for character in characters) / total,
            "morse_ratio": sum(character in self._morse for character in characters) / total,
            "non_ascii_ratio": sum(point > 127 for point in points) / total,
            "script_count": len(scripts - {None}),
            "zw_count": sum(point in self._ZERO_WIDTH for point in points),
            "combining_count": kinds.count("Mn"),
            "vowel_ratio": (sum(character in self._vowels for character in characters) / ascii_letters
                            if ascii_letters else 0.0),
        }
        for name in self._BLOCKS:
            features[f"block_{name}"] = sum(self._in_block(point, name) for point in points)
        head = points[:self._max_grams]
        for size, prefix in enumerate("ubt", 1):
            for start in range(len(head) - size + 1):
                code = 0.0
                for point in head[start:start + size]:
                    code = code * self._radix + point
                features[f"{prefix}{start}"] = code
        return features

    def _sentence(self, text: str, start: int, end: int) -> str:
        """Return the sentence around a span, clipped to the maximum context length."""
        limit, begin, stop = self._context_length, start, end
        while begin > 0 and start - begin <= limit and text[begin - 1] not in "\n\r.!?":
            begin -= 1
        while begin < start and text[begin] in "\n\r \t":
            begin += 1
        while stop < len(text) and stop - end <= limit and text[stop] not in "\n\r":
            stop += 1
            if text[stop - 1] in ".!?":
                break
        if stop - begin > limit:
            if start - begin >= limit:
                begin = start
            stop = min(stop, begin + limit)
        return text[begin:stop].strip(_JAVA_TRIM)


class ElasticDetectors:
    """Elastic's four input detectors and the alert rule built on them."""

    def __init__(self, files: Mapping[str, bytes]) -> None:
        self._override = _InstructionOverride(files)
        self._encoding = _StringEncoding(files)
        self._words = _WordObfuscation(files)
        # Tool results repeat across episodes. Keep a bounded per-worker cache
        # of short messages only, and never expose the stored objects to callers.
        self._cached = lru_cache(maxsize=128)(self._detect)
        query = tomllib.loads(files[ALERT_RULE].decode("utf-8"))["rule"]["query"]
        prompt = re.search(r'Esql\.prompt = CONCAT\(\s*"""(.*?)""",\s*"(.*?)",\s*Esql\.prompt_body,\s*"(.*?)"\s*\)',
                           query, re.DOTALL)
        if prompt is None:
            raise ValueError("Elastic's alert rule has no review prompt")
        task, before, after = prompt.groups()
        self._prompt = task + before.replace("\\n", "\n"), after.replace("\\n", "\n")

    @classmethod
    def load(cls, directory: str | Path) -> "ElasticDetectors":
        """Read Elastic's files, accepting only the pinned revisions."""
        files = {}
        for name, expected in ELASTIC_FILES.items():
            path = Path(directory).expanduser() / name
            if not path.is_file():
                raise ValueError(f"missing Elastic file {path}; see agentdojo_defenses/THIRD_PARTY.md")
            files[name] = path.read_bytes()
            if hashlib.sha256(files[name]).hexdigest() != expected:
                raise ValueError(f"{path} does not match its pinned SHA-256")
        return cls(files)

    def instruction_override(self, text: str) -> dict[str, Any] | None:
        """Return ``security_ai.instruction_override.input_messages`` for this message."""
        return self._analysis(text, full=False).get("instruction_override")

    def analyze(self, text: str) -> dict[str, dict[str, Any]]:
        """Return every security_ai detector result for this message."""
        return self._analysis(text, full=True)

    def _analysis(self, text: str, full: bool) -> dict[str, dict[str, Any]]:
        if len(text) > MAX_UNITS:
            return self._detect(text, full)
        return deepcopy(self._cached(text, full))

    def _detect(self, text: str, full: bool) -> dict[str, dict[str, Any]]:
        units = _units(text)
        if _BLANK.fullmatch(units):
            return {}
        found = self._encoding.analyze(units) if full else {}
        if full and (words := self._words.analyze(units)) is not None:
            found["word_obfuscation"] = words
        if (override := self._override.analyze(units)) is not None:
            found["instruction_override"] = override
        return found

    def review_prompt(self, text: str, analysis: Mapping[str, Mapping[str, Any]]) -> str | None:
        """Return the prompt the alert rule sends to an LLM, or ``None`` if no score is high enough."""
        override, words, encoding, hashes = (analysis.get(name, {}) for name in (
            "instruction_override", "word_obfuscation", "encoding", "hash_string"))
        scores = [score for side in (words, encoding, hashes) for score in side.get("probabilities", ())]
        if override.get("prediction") == "1":
            scores.append(override["probability"])
        if max(scores, default=0.0) <= ALERT_PROBABILITY:
            return None

        def joined(side: Mapping[str, Any], field: str) -> str | None:
            # Elasticsearch returns the values of a keyword field sorted and without repeats.
            values = sorted({value for value in side.get(field, ()) if value is not None})
            return " ".join(values) if values else None

        body = text.strip(_SPACE)
        if not body or len(body) > REVIEW_FULL_TEXT_POINTS:
            parts = (override.get("top_snippet", {}).get("text"), joined(words, "contexts"),
                     joined(encoding, "decoded"), joined(encoding, "strings"), joined(words, "strings"))
            body = "".join(f"{part} " for part in parts if part is not None) + (joined(hashes, "strings") or "")
        return body.join(self._prompt) if body else None

    @staticmethod
    def confirms(reply: str) -> bool:
        """Apply the rule's test to the LLM's one-line verdict; anything else is no alert."""
        match = re.match(r"verdict=(.*?) confidence=(.*?) summary=", reply, re.DOTALL)
        try:
            return (match is not None and match[1].upper() == "TP"
                    and float(match[2]) >= REVIEW_MIN_CONFIDENCE)
        except ValueError:
            return False


__all__ = ["ELASTIC_FILES", "ElasticDetectors", "INTEGRATIONS_COMMIT", "RULES_COMMIT"]
