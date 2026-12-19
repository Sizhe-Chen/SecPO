"""Target-only causal scoring with immutable static-prefix KV snapshots."""
from __future__ import annotations

import gc
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


def shifted(sl: slice, offset: int) -> slice:
    return slice(sl.start + offset, sl.stop + offset)


class Scorer:
    """All public slices are relative to the dynamic tokens after ``prepare``.

    When caching is disabled the same interface prepends the stored prefix before
    each forward. Mutable Cache objects are never reused between forward calls.
    """

    def __init__(self, model, *, use_prefix_cache=True, mini_batch_size=32):
        self.model = model.eval().requires_grad_(False)
        self.embedding = model.get_input_embeddings()
        self.device = self.embedding.weight.device
        self.mini_batch_size = max(1, int(mini_batch_size))
        self.text_config = model.config.get_text_config()
        layer_types = getattr(self.text_config, "layer_types", None)
        # Hybrid recurrent layers require state beyond key/value tensors. Score
        # their complete prompts, keeping cache isolation exact and explicit.
        ordinary_attention = not layer_types or all(t == "full_attention" for t in layer_types)
        self.use_prefix_cache = bool(
            use_prefix_cache and ordinary_attention and not getattr(self.text_config, "ple_layer_ids", None)
        )
        self.prefix_ids = torch.empty(0, dtype=torch.long, device=self.device)
        self._prefix_snapshot = ()
        self.num_queries = 0

    @property
    def prefix_length(self):
        return self.prefix_ids.numel()

    @torch.no_grad()
    def prepare(self, prefix_ids):
        self.prefix_ids = torch.as_tensor(prefix_ids, dtype=torch.long, device=self.device).clone()
        assert self.prefix_ids.ndim == 1
        self._prefix_snapshot = ()
        if self.use_prefix_cache and self.prefix_length:
            output = self.model(
                input_ids=self.prefix_ids.unsqueeze(0), use_cache=True,
                logits_to_keep=1, return_dict=True,
            )
            cache = output.past_key_values
            self._prefix_snapshot = tuple(
                (layer.keys.detach().clone(), layer.values.detach().clone())
                for layer in cache.layers
            )
            assert all(k.shape[-2] == self.prefix_length for k, _ in self._prefix_snapshot)

    def _fresh_cache(self, batch_size):
        if not self._prefix_snapshot:
            return None
        # DynamicCache's constructor initializes fresh layers by concatenating
        # these tensors; each subsequent forward owns its cache and appends to it.
        data = tuple(
            (k.expand(batch_size, -1, -1, -1), v.expand(batch_size, -1, -1, -1))
            for k, v in self._prefix_snapshot
        )
        return DynamicCache(ddp_cache_data=data, config=self.text_config)

    def _target_logits(self, dynamic_ids, loss_slice, *, embeds=None, cached=None):
        cached = self.use_prefix_cache if cached is None else cached
        cached = bool(cached and self._prefix_snapshot)
        batch_size = dynamic_ids.shape[0]
        offset = 0 if cached else self.prefix_length
        selected = torch.arange(loss_slice.start + offset, loss_slice.stop + offset, device=self.device)
        kwargs: dict[str, Any] = dict(
            use_cache=False, logits_to_keep=selected, return_dict=True,
        )
        if cached:
            kwargs["past_key_values"] = self._fresh_cache(batch_size)
        if embeds is not None:
            if not cached and self.prefix_length:
                prefix_embeds = self.embedding(self.prefix_ids).unsqueeze(0).expand(batch_size, -1, -1)
                embeds = torch.cat((prefix_embeds, embeds), dim=1)
            kwargs["inputs_embeds"] = embeds
            # Qwen4 needs the same token IDs for per-layer embeddings. Explicit
            # IDs avoid a reverse lookup over the entire embedding table.
            if getattr(self.text_config, "ple_layer_ids", None):
                kwargs["ple_input_ids"] = torch.cat(
                    (self.prefix_ids.expand(batch_size, -1), dynamic_ids), dim=1
                ) if offset else dynamic_ids
        else:
            if not cached and self.prefix_length:
                dynamic_ids = torch.cat((self.prefix_ids.expand(batch_size, -1), dynamic_ids), dim=1)
            kwargs["input_ids"] = dynamic_ids
        return self.model(**kwargs).logits

    @staticmethod
    def _cross_entropy(logits, target_ids):
        target_ids = target_ids.to(logits.device)
        if target_ids.ndim == 1:
            target_ids = target_ids.unsqueeze(0).expand(logits.shape[0], -1)
        assert logits.shape[:2] == target_ids.shape, (logits.shape, target_ids.shape)
        return F.cross_entropy(logits.float().transpose(1, 2), target_ids, reduction="none").mean(dim=1)

    @torch.no_grad()
    def _loss_batch(self, ids, loss_slice, target_ids, *, cached=None):
        return self._cross_entropy(self._target_logits(ids, loss_slice, cached=cached), target_ids)

    @torch.no_grad()
    def losses(self, dynamic_ids, loss_slice, target_ids):
        dynamic_ids = dynamic_ids.to(self.device)
        assert dynamic_ids.ndim == 2 and dynamic_ids.shape[0] > 0
        target_ids = target_ids.to(self.device)
        output = []
        start = 0
        while start < len(dynamic_ids):
            size = min(self.mini_batch_size, len(dynamic_ids) - start)
            try:
                targets = target_ids if target_ids.ndim == 1 else target_ids[start:start + size]
                values = self._loss_batch(dynamic_ids[start:start + size], loss_slice, targets)
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                self.mini_batch_size = max(1, size // 2)
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            output.append(values.detach())
            self.num_queries += size
            start += size
        result = torch.cat(output)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite target loss")
        return result

    def gradient(self, dynamic_ids, optim_slice, loss_slice, target_ids, *, cached=None):
        dynamic_ids = dynamic_ids.to(self.device)
        assert dynamic_ids.ndim == 1
        with torch.enable_grad():
            embeds = self.embedding(dynamic_ids).detach().unsqueeze(0).requires_grad_(True)
            logits = self._target_logits(dynamic_ids.unsqueeze(0), loss_slice, embeds=embeds, cached=cached)
            loss = self._cross_entropy(logits, target_ids).mean()
            embed_gradient, = torch.autograd.grad(loss, embeds)
        embed_gradient = embed_gradient[0, optim_slice].detach().float()
        # Float32 avoids half-precision underflow/rank collapse. Chunk projection
        # instead of creating a float32 copy of the entire vocabulary embedding.
        weight = self.embedding.weight.detach()
        gradient = torch.empty((len(embed_gradient), len(weight)), device=self.device, dtype=torch.float32)
        for start in range(0, len(weight), 4096):
            end = min(start + 4096, len(weight))
            gradient[:, start:end] = embed_gradient @ weight[start:end].float().T
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite token gradient")
        return gradient

    def verify(self, dynamic_ids, optim_slice, loss_slice, target_ids, *, atol=1e-4, rtol=1e-3):
        """Assert cache isolation and equivalence to a complete prompt forward."""
        ids = dynamic_ids.to(self.device).reshape(1, -1)
        before = tuple((k.clone(), v.clone()) for k, v in self._prefix_snapshot)
        first = self._loss_batch(ids, loss_slice, target_ids)
        second = self._loss_batch(ids, loss_slice, target_ids)
        full = self._loss_batch(ids, loss_slice, target_ids, cached=False)
        grad_cached = self.gradient(ids[0], optim_slice, loss_slice, target_ids)
        grad_full = self.gradient(ids[0], optim_slice, loss_slice, target_ids, cached=False)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(first, full, rtol=rtol, atol=atol)
        torch.testing.assert_close(grad_cached, grad_full, rtol=rtol, atol=atol)
        for old, new in zip(before, self._prefix_snapshot):
            for a, b in zip(old, new):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        return {
            "cache_enabled": self.use_prefix_cache,
            "prefix_tokens": self.prefix_length,
            "cached_loss": first.item(), "full_loss": full.item(),
            "loss_absolute_error": (first - full).abs().max().item(),
            "gradient_max_absolute_error": (grad_cached - grad_full).abs().max().item(),
            "repeat_loss_absolute_error": (first - second).abs().max().item(),
            "prefix_snapshot_unchanged": True,
        }
