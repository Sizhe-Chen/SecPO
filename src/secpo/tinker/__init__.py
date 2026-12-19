"""Optional Tinker backend for SecPO and DPO (MetaSecAlign) LoRA training.

It reads the same prepared preference files as the GPU trainer and computes
the same objective, but runs the policy and reference models on Tinker
instead of local GPUs. Configuration, data, and loss code import without the
Tinker SDK; only training needs ``pip install -e '.[tinker]'``.
"""

from .config import TinkerTrainingConfig, load_tinker_config, parse_tinker_config
from .data import (
    LoadedPreferences,
    ShiftedSequence,
    TokenizedPair,
    load_preferences,
    tokenize_pair,
)
from .loss import compute_preference_loss
from .runner import (
    Preflight,
    RunResult,
    TrainingPlan,
    build_training_plan,
    run_preflight,
    run_training,
)

__all__ = [
    "LoadedPreferences",
    "Preflight",
    "RunResult",
    "ShiftedSequence",
    "TinkerTrainingConfig",
    "TokenizedPair",
    "TrainingPlan",
    "build_training_plan",
    "compute_preference_loss",
    "load_preferences",
    "load_tinker_config",
    "parse_tinker_config",
    "run_preflight",
    "run_training",
    "tokenize_pair",
]
