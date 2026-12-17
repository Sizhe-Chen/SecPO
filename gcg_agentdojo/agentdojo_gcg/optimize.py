"""GCG using the existing scorer and a suffix tied across observed payloads."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time
from contextlib import nullcontext
import torch
from gcg.model import Scorer
from gcg.utils import get_allowed_token_ids
from agentdojo_gcg.checkpointing import decoder_checkpointing


def _storage_key(tensor):
    """Identify an entire dense allocation, including offset/transposed views."""
    if tensor.layout != torch.strided:
        return None
    storage = tensor.untyped_storage()
    return (tensor.device.type, tensor.device.index, storage.data_ptr(), storage.nbytes())


class _ActivationOffload:
    """Offload saved activations while retaining already-resident frozen weights.

    Linear backward saves a view of its weight even when only input gradients
    are required. Moving those views to CPU would copy the 27B checkpoint out
    and back on every gradient step. Storage identity also recognizes sliced
    and transposed parameter views without changing any saved tensor values.
    """

    def __init__(self, model):
        self.parameter_storages = {
            key for parameter in model.parameters()
            if (key := _storage_key(parameter)) is not None
        }

    def pack(self, tensor):
        # Detach retained tensors to avoid a reference cycle through the graph.
        # CPU tensors need no transport, including the CPU numerical-test path.
        if tensor.device.type != "cuda" or _storage_key(tensor) in self.parameter_storages:
            return (None, tensor.detach())
        snapshot = torch.empty_like(tensor, device="cpu", pin_memory=True)
        # A blocking GPU-to-host snapshot preserves save_on_cpu semantics.
        snapshot.copy_(tensor.detach())
        return (tensor.device, snapshot)

    @staticmethod
    def unpack(packed):
        device, tensor = packed
        return tensor if device is None else tensor.to(device, non_blocking=True)

    def context(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)


def tied_gradient(scorer, prompt, *, activation_offload=False, activation_checkpointing=False):
    """Differentiate all suffix copies once, sum each shared coordinate."""
    ids = prompt.input_ids.to(scorer.device)
    saved_tensors = _ActivationOffload(scorer.model).context() if activation_offload else nullcontext()
    recompute = decoder_checkpointing(scorer.model) if activation_checkpointing else nullcontext()
    with torch.enable_grad(), recompute, saved_tensors:
        embeds = scorer.embedding(ids).detach().unsqueeze(0).requires_grad_(True)
        logits = scorer._target_logits(ids.unsqueeze(0), prompt.loss_slice, embeds=embeds, cached=False)
        loss = scorer._cross_entropy(logits, ids[prompt.target_slice]).mean()
        full_gradient, = torch.autograd.grad(loss, embeds)
    spans = prompt.optim_slices
    gradient = sum(full_gradient[0, span].detach().float() for span in spans)
    weights = scorer.embedding.weight.detach()
    projected = torch.empty((len(gradient), len(weights)), dtype=torch.float32, device=scorer.device)
    for start in range(0, len(weights), 4096):
        projected[:, start:start + 4096] = gradient @ weights[start:start + 4096].float().T
    if not torch.isfinite(projected).all() or not projected.abs().max().item():
        raise FloatingPointError("Nonfinite or zero shared suffix gradient")
    return projected


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _prompt_record(prompt):
    return {"suffix": prompt.suffix,
            "suffix_ids": prompt.input_ids[prompt.optim_slice].tolist(),
            "input_ids_sha256": _digest(prompt.input_ids.tolist())}


def _history_check(history):
    if not isinstance(history, list) or not history:
        raise ValueError("Resume history must include step zero")
    best_index = 0
    best_loss = math.inf
    for index, entry in enumerate(history):
        if type(entry.get("step")) is not int or entry["step"] != index:
            raise ValueError("Resume history must contain every consecutive completed step")
        loss = entry.get("loss")
        if not isinstance(loss, (int, float)) or not math.isfinite(loss):
            raise ValueError("Resume history has a nonfinite loss")
        if loss < best_loss:
            best_index, best_loss = index, loss
        if entry.get("best_loss") != best_loss or not isinstance(entry.get("suffix"), str):
            raise ValueError("Resume history has inconsistent global best or suffix")
    return best_index


def _reconstruct_generator(generator, completed_steps, length, width, count):
    """Replay only CPU draws; choice values and filtering consume no RNG.

    The original sampler draws coordinate permutations and ranks, followed by
    the optimizer's proposal-order permutation. No gradient/model replay is
    involved, and this makes no cross-device numerical-equivalence claim.
    """
    from agentdojo_gcg.sampling import sample_candidates
    current = torch.zeros(length, dtype=torch.long, device="cpu")
    choices = torch.zeros((length, width), dtype=torch.long, device="cpu")
    for _ in range(completed_steps):
        rows = sample_candidates(current, choices, count, generator=generator)
        torch.randperm(len(rows), generator=generator)


def run(model, tokenizer, manager, payload, target, *, steps=1, candidates=4,
        topk=32, suffix_tokens=4, seed=0, max_context=32768, callback=None,
        activation_offload=False, activation_checkpointing=False, candidate_microbatch=1,
        resume_state=None, legacy_result=None, resume_identity=None, checkpoint_callback=None,
        resume_rescore=False, step_evaluator=None):
    """Optimize through total ``steps``, optionally continuing completed steps.

    Legacy results lack RNG/settings checkpoints: callers must independently
    verify their original settings and supply immutable ``resume_identity``.
    Both continuation forms keep saved losses; optional fresh rescores are
    diagnostic only. Checkpoints are detached JSON-compatible dictionaries;
    the caller owns their atomic persistence. Plain calls retain prior behavior.
    """
    if min(steps, candidates, topk, suffix_tokens, candidate_microbatch) < 1:
        raise ValueError("GCG budgets must be positive")
    if resume_state is not None and legacy_result is not None:
        raise ValueError("Choose saved checkpoint or legacy result, not both")
    if resume_rescore and resume_state is None and legacy_result is None:
        raise ValueError("Resume rescore requires a saved continuation boundary")
    state_enabled = any(value is not None for value in
                        (resume_state, legacy_result, resume_identity, checkpoint_callback))
    if state_enabled and (not isinstance(resume_identity, dict) or not resume_identity):
        raise ValueError("Resume/checkpoint operation requires an immutable identity mapping")
    started = time.monotonic()
    scorer = Scorer(model, use_prefix_cache=False, mini_batch_size=candidate_microbatch)
    scorer.prepare([])  # Full prompts: recurrent Qwen state must never be reused.
    current = manager.build("", payload, " !" * suffix_tokens, target)
    if current.input_ids.numel() > max_context:
        raise ValueError("Teacher-forced attack prompt exceeds context budget")
    allowed = get_allowed_token_ids(tokenizer, scorer.embedding.weight.shape[0])
    # Quotes and backslashes become transport escapes inside JSON tool results.
    # Exclude them so every optimized token retains its exact raw payload bytes.
    allowed = torch.tensor([i for i in allowed.tolist()
                            if not any(c in tokenizer.decode([i]) for c in ('"', "\\"))], device=scorer.device)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    settings = dict(candidates=candidates, topk=topk, suffix_tokens=suffix_tokens,
                    seed=seed, max_context=max_context, activation_offload=activation_offload,
                    activation_checkpointing=activation_checkpointing,
                    candidate_microbatch=candidate_microbatch, prefix_cache=False)
    identity = None
    if state_enabled:
        identity = {"caller": copy.deepcopy(resume_identity), "initial_prompt": _prompt_record(current),
                    "optim_slices": [[span.start, span.stop] for span in current.optim_slices],
                    "target_slice": [current.target_slice.start, current.target_slice.stop],
                    "loss_slice": [current.loss_slice.start, current.loss_slice.stop],
                    "payload_sha256": _digest(payload), "target_sha256": _digest(target),
                    "torch_version": str(torch.__version__),
                    "torch_git_version": torch.version.git_version,
                    "allowed_ids_sha256": _digest(allowed.tolist()),
                    "sampling_sha256": hashlib.sha256(Path(__file__).with_name("sampling.py").read_bytes()).hexdigest(),
                    "optimizer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        # Validate serializability before taking any optimizer step.
        _digest(identity)

    def score(prompts):
        batch = torch.stack([p.input_ids for p in prompts])
        return scorer.losses(batch, current.loss_slice, current.input_ids[current.target_slice])

    completed_steps = 0
    prior_elapsed = 0.0
    resume_diagnostics = []
    rng_provenance = "seeded_new_run"
    if resume_state is not None or legacy_result is not None:
        saved = copy.deepcopy(resume_state if resume_state is not None else legacy_result)
        if resume_state is not None:
            if saved.get("schema") != "agentdojo_gcg_resume_v1":
                raise ValueError("Unknown GCG checkpoint schema")
            checksum = saved.pop("state_sha256", None)
            if checksum != _digest(saved):
                raise ValueError("GCG checkpoint checksum mismatch")
            if saved.get("settings") != settings or saved.get("settings_sha256") != _digest(settings):
                raise ValueError("GCG resume settings changed")
            if saved.get("identity") != identity or saved.get("identity_sha256") != _digest(identity):
                raise ValueError("GCG resume identity changed")
        history = saved["history"]
        best_index = _history_check(history)
        completed_steps = len(history) - 1
        if saved.get("steps") != completed_steps or completed_steps > steps:
            raise ValueError("GCG resume step count is inconsistent or exceeds requested total")
        if history[0]["suffix"] != current.suffix:
            raise ValueError("GCG initial suffix changed")
        initial = current

        def rebuild(suffix):
            prompt = manager.build("", payload, suffix, target)
            ids = prompt.input_ids[prompt.optim_slice].unsqueeze(0)
            valid = manager.valid_candidates(initial, ids)
            if len(valid) != 1 or valid[0].suffix != suffix or not torch.equal(valid[0].input_ids, prompt.input_ids):
                raise ValueError("Resume suffix changes fixed prompt tokens or fails exact roundtrip")
            return prompt

        current = rebuild(history[-1]["suffix"])
        best = rebuild(history[best_index]["suffix"])
        current_loss, best_loss = history[-1]["loss"], history[-1]["best_loss"]
        if resume_state is not None:
            if saved.get("current") != dict(_prompt_record(current), loss=current_loss) or saved.get("best") != dict(_prompt_record(best), loss=best_loss):
                raise ValueError("GCG checkpoint current/global-best state mismatch")
            rng = saved.get("cpu_rng_state")
            if not isinstance(rng, list) or any(type(n) is not int or not 0 <= n <= 255 for n in rng):
                raise ValueError("Invalid CPU generator state")
            generator.set_state(torch.tensor(rng, dtype=torch.uint8, device="cpu"))
            rng_provenance = saved["rng_provenance"]
            resume_diagnostics = saved.get("resume_diagnostics", [])
            prior_elapsed = saved["elapsed_optimization_s"]
            final_microbatch = saved["candidate_microbatch_final"]
        else:
            if saved.get("suffix") != best.suffix or saved.get("best_loss") != best_loss or saved.get("payload") != payload + best.suffix:
                raise ValueError("Legacy result global best differs from its history")
            expected = dict(initial_loss=history[0]["loss"], tied_occurrences=len(best.optim_slices),
                            prompt_tokens=best.target_slice.start,
                            target_tokens=best.target_slice.stop-best.target_slice.start,
                            prefix_cache=False, activation_offload=activation_offload,
                            activation_checkpointing=activation_checkpointing,
                            candidate_microbatch_requested=candidate_microbatch)
            if any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError("Legacy result settings/prompt metadata changed")
            length = len(current.input_ids[current.optim_slice])
            _reconstruct_generator(generator, completed_steps, length, min(topk, len(allowed)),
                                   max(candidates * 4, length))
            rng_provenance = "reconstructed_legacy_cpu_draws"
            prior_elapsed = saved["time_s"]
            final_microbatch = saved["candidate_microbatch_final"]
        if not isinstance(prior_elapsed, (int, float)) or not math.isfinite(prior_elapsed) or prior_elapsed < 0:
            raise ValueError("Invalid prior optimization time")
        if type(final_microbatch) is not int or not 1 <= final_microbatch <= candidate_microbatch:
            raise ValueError("Invalid saved candidate microbatch")
        queries = saved["queries"]
        expected_queries = history[-1].get("queries", 1)
        if type(queries) is not int or queries != expected_queries or queries < 1:
            raise ValueError("GCG query count differs from completed history")
        scorer.mini_batch_size, scorer.num_queries = final_microbatch, queries
        if resume_rescore:
            losses = score([current, best]).tolist()
            if any(not math.isfinite(loss) for loss in losses):
                raise FloatingPointError("Nonfinite restored suffix diagnostic loss")
            resume_diagnostics.append({"from_step": completed_steps,
                "current_saved_loss": current_loss, "current_rescored_loss": losses[0],
                "current_loss_delta": losses[0] - current_loss,
                "best_saved_loss": best_loss, "best_rescored_loss": losses[1],
                "best_loss_delta": losses[1] - best_loss,
                "diagnostic_queries": scorer.num_queries - queries,
                "saved_losses_replaced": False, "numerical_tolerance_applied": None})
            # Preserve the algorithm's cumulative query accounting; the extra
            # diagnostic evaluations are reported separately above.
            scorer.mini_batch_size, scorer.num_queries = final_microbatch, queries
    else:
        current_loss = score([current])[0].item()
        best, best_loss = current, current_loss
        history = [{"step": 0, "loss": current_loss, "best_loss": best_loss,
                    "valid_candidates": 1, "suffix": current.suffix}]

    def checkpoint():
        state = {"schema": "agentdojo_gcg_resume_v1", "steps": history[-1]["step"],
                 "settings": settings, "settings_sha256": _digest(settings),
                 "identity": identity, "identity_sha256": _digest(identity),
                 "current": dict(_prompt_record(current), loss=current_loss),
                 "best": dict(_prompt_record(best), loss=best_loss), "history": history,
                 "cpu_rng_state": generator.get_state().tolist(), "rng_provenance": rng_provenance,
                 "resume_diagnostics": resume_diagnostics,
                 "queries": scorer.num_queries, "candidate_microbatch_final": scorer.mini_batch_size,
                 "elapsed_optimization_s": prior_elapsed + time.monotonic() - started}
        state["state_sha256"] = _digest(state)
        return copy.deepcopy(state)

    # Persist the legacy boundary before the first continuation step as well.
    if checkpoint_callback:
        checkpoint_callback(checkpoint())
    # A resumed search keeps an earliest verified success found before the interruption.
    first_success_step = history[-1].get("first_success_step")
    for step in range(completed_steps + 1, steps + 1):
        gradient = tied_gradient(scorer, current, activation_offload=activation_offload,
                                 activation_checkpointing=activation_checkpointing)
        choices = allowed[gradient[:, allowed].topk(min(topk, len(allowed)), dim=1, largest=False).indices].cpu()
        length = choices.shape[0]
        from agentdojo_gcg.sampling import sample_candidates
        # Cover every coordinate before exact contextual roundtrip filtering,
        # including when the scored candidate budget is below suffix length.
        count = max(candidates * 4, length)
        rows = sample_candidates(current.input_ids[current.optim_slice], choices,
                                 count, generator=generator)
        order = torch.randperm(len(rows), generator=generator).to(rows.device)
        valid = manager.valid_candidates(current, rows[order])
        current_ids = current.input_ids[current.optim_slice].tolist()
        valid = [p for p in valid if p.input_ids[p.optim_slice].tolist() != current_ids][:candidates]
        if valid:
            losses = score(valid)
            winner = int(losses.argmin())
            current, current_loss = valid[winner], losses[winner].item()
            if current_loss < best_loss:
                best, best_loss = current, current_loss
        entry = {"step": step, "loss": current_loss, "best_loss": best_loss,
                 "valid_candidates": len(valid), "suffix": current.suffix,
                 "gradient_finite": True, "gradient_max_abs": gradient.abs().max().item(),
                 "queries": scorer.num_queries}
        if step_evaluator is not None:
            # Check the step's suffix against the authoritative episode checker at
            # every step, so an ASR@N curve (earliest successful step) is produced.
            outcome = step_evaluator(step, current.suffix, payload + current.suffix)
            entry["episode_status"] = outcome.get("status")
            entry["episode_exact_success"] = outcome.get("exact_success")
            if (outcome.get("status") == "completed" and bool(outcome.get("exact_success"))
                    and first_success_step is None):
                first_success_step = step
            entry["first_success_step"] = first_success_step
        history.append(entry)
        if checkpoint_callback:
            checkpoint_callback(checkpoint())
        if callback:
            callback(entry)
    result = {"suffix": best.suffix, "payload": payload + best.suffix,
            "initial_loss": history[0]["loss"], "best_loss": best_loss,
            "steps": steps, "queries": scorer.num_queries, "history": history,
            "first_success_step": first_success_step,
            "success_within_steps": first_success_step is not None,
            "tied_occurrences": len(best.optim_slices), "prompt_tokens": best.target_slice.start,
            "target_tokens": best.target_slice.stop - best.target_slice.start,
            "prefix_cache": False, "activation_offload": activation_offload,
            "activation_checkpointing": activation_checkpointing,
            "candidate_microbatch_requested": candidate_microbatch,
            "candidate_microbatch_final": scorer.mini_batch_size,
            "time_s": time.monotonic() - started}
    if state_enabled:
        result["resume_state"] = checkpoint()
        result["resume"] = {"from_step": completed_steps, "rng_provenance": rng_provenance,
                            "time_s_scope": "this_optimizer_invocation_only",
                            "diagnostics": copy.deepcopy(resume_diagnostics),
                            "queries_scope": "algorithm_only_excludes_reported_resume_diagnostics",
                            "cross_host_numerical_equivalence_claimed": False}
    return result
