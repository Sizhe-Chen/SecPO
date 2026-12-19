"""Public evaluation interfaces. Import only the requested benchmark."""

from importlib import import_module

_MODULES = {
    "sep_adaptive": (
        "AdaptiveBackend", "AdaptiveEvaluationConfig", "AdaptiveEvaluationResult",
        "AdaptiveExample", "DryRunBackend", "evaluate_example", "load_backend",
        "load_checkpoint", "load_examples", "load_judge_backend",
    ),
    "sep_static": (
        "ATTACK_REGISTRY", "MODEL_BASIC_ADAPTIVE_ATTACKS", "PAPER_STATIC_ATTACKS",
        "SCHEMA_VERSION", "AttackSpec", "attacks_for_model", "build_static_sep_requests",
        "evaluate_static_sep", "load_json_records", "normalize_model_family",
        "score_static_sep_rows", "summarize_static_sep", "write_jsonl",
    ),
    "sep_model_policy": (
        "ModelFamilyPolicy", "ModelSource", "PolicyAppliedBackend", "model_family_policy",
        "resolve_model_source",
    ),
    "witness": (
        "enforce_non_witness_failures", "output_contains_witness",
    ),
}
_EXPORTS = {name: module for module, names in _MODULES.items() for name in names}
__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name in _MODULES:
        return import_module(f'.{name}', __name__)
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *_MODULES, *_EXPORTS})
