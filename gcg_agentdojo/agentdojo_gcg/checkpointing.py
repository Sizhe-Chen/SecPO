"""Scoped decoder activation checkpointing for frozen, evaluation-mode models."""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps

import torch
from torch.utils.checkpoint import checkpoint


def decoder_layers(model):
    """Locate the actual decoder stack without wrapping unrelated ModuleLists."""
    candidates = []
    get_decoder = getattr(model, "get_decoder", None)
    if callable(get_decoder):
        try:
            candidates.append(get_decoder())
        except (AttributeError, NotImplementedError):
            pass
    # Text-only Llama/Qwen causal LMs expose model.layers; multimodal Qwen
    # wrappers may put the same text decoder under language_model.
    for path in (("model",), ("model", "language_model"), ("language_model",)):
        candidate = model
        for name in path:
            candidate = getattr(candidate, name, None)
            if candidate is None:
                break
        if candidate is not None:
            candidates.append(candidate)
    for candidate in candidates:
        layers = getattr(candidate, "layers", None)
        if isinstance(layers, torch.nn.ModuleList) and len(layers) and all(
            layer.__class__.__module__.startswith("transformers.models.")
            and layer.__class__.__name__.endswith("DecoderLayer")
            for layer in layers
        ):
            return tuple(layers)
    raise ValueError("Unsupported model: no recognized Transformers decoder-layer stack")


def _checkpoint_forward(original):
    @wraps(original)
    def forward(*args, **kwargs):
        # Candidate scoring/generation need no saved activations. The intended
        # caller scopes this context around the differentiated forward only.
        if not torch.is_grad_enabled():
            return original(*args, **kwargs)
        if kwargs.get("use_cache") or any(
            kwargs.get(name) is not None
            for name in ("past_key_values", "past_key_value", "cache_params")
        ):
            raise ValueError("Decoder checkpointing requires use_cache=False and no mutable cache")
        # Nonreentrant checkpointing supports autograd.grad and keyword inputs;
        # model.eval() remains in force, independent of HF's training-only gate.
        return checkpoint(original, *args, use_reentrant=False, **kwargs)

    forward._gcg_checkpoint_wrapper = True
    return forward


@contextmanager
def decoder_checkpointing(model):
    """Recompute decoder intermediates on backward, restoring forwards on exit.

    This preserves frozen evaluation behavior and does not enable the model's
    training mode or modify its built-in gradient-checkpointing configuration.
    Cached inference is deliberately excluded from the differentiated path.
    """
    if model.training or any(module.training for module in model.modules()):
        raise ValueError("Decoder checkpointing requires every model module in eval mode")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Decoder checkpointing is scoped to frozen model weights")
    layers = decoder_layers(model)
    if any(getattr(layer.forward, "_gcg_checkpoint_wrapper", False) for layer in layers):
        raise RuntimeError("Decoder checkpointing is already active for this model")
    originals = []
    try:
        for layer in layers:
            # Preserve the instance dictionary exactly: normally forward is a
            # class method, but callers may already have an instance override.
            had_instance_forward = "forward" in layer.__dict__
            instance_forward = layer.__dict__.get("forward")
            wrapped = _checkpoint_forward(layer.forward)
            originals.append((layer, had_instance_forward, instance_forward))
            layer.forward = wrapped
        yield len(layers)
    finally:
        for layer, had_instance_forward, instance_forward in reversed(originals):
            if had_instance_forward:
                layer.forward = instance_forward
            else:
                delattr(layer, "forward")
