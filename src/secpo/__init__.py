"""Reference implementation of benign-reference SecPO.

Top-level exports are loaded lazily so the dependency-light evaluation and
release-audit tools can run without importing the training stack or CUDA.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


__version__ = "0.3.5"

_EXPORTS = {
    "IGNORE_INDEX": "constants",
    "BenignReferenceCollator": "data",
    "PreferenceExample": "data",
    "PreferenceSchemaError": "data",
    "SecPOLossOutput": "loss",
    "SecPOTrainer": "trainer",
    "build_input_and_labels": "data",
    "derive_clean_prompt": "data",
    "load_preference_dataset": "data",
    "model_sequence_logps": "trainer",
    "secpo_loss": "loss",
    "sequence_logps": "loss",
    "validate_preference_record": "data",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})
