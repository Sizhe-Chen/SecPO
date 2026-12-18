"""Tiny deterministic CPU checks for optimizer continuation, no model downloads."""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch


class FakeScorer:
    def __init__(self, model, **kwargs):
        self.model = model
        self.device = torch.device("cpu")
        self.embedding = SimpleNamespace(weight=torch.empty(128, 1))
        self.mini_batch_size = kwargs["mini_batch_size"]
        self.num_queries = 0

    def prepare(self, prompts):
        pass

    def losses(self, batch, loss_slice, target):
        self.num_queries += len(batch)
        return ((batch[:, 1:-2].float() - torch.tensor([68, 67, 66, 65])) ** 2).sum(1)


class Tokenizer:
    def decode(self, ids):
        return "".join(chr(int(i)) for i in ids)


class Manager:
    def __init__(self):
        self.proposals = []

    def build(self, instruction, payload, suffix, target):
        ids = torch.tensor([11, *map(ord, suffix), 12, 13])
        return SimpleNamespace(input_ids=ids, suffix=suffix, optim_slice=slice(1, len(ids)-2),
                               optim_slices=(slice(1, len(ids)-2),),
                               target_slice=slice(len(ids)-2, len(ids)),
                               loss_slice=slice(len(ids)-3, len(ids)-1))

    def valid_candidates(self, base, rows):
        if len(rows) > 1:
            self.proposals.append(rows.tolist())
        seen, prompts = set(), []
        for row in rows.tolist():
            if tuple(row) in seen:
                continue
            seen.add(tuple(row))
            prompts.append(self.build("", "seed", "".join(map(chr, row)), "target"))
        return prompts


def gradient(scorer, prompt, **kwargs):
    # Unique rankings produce reproducible proposals; the optimizer may move
    # uphill after finding the minimum, distinguishing current from global best.
    return (torch.arange(128)[None, :] - torch.tensor([68, 67, 66, 65])[:, None]).float().square() + .01


def load_optimizer():
    # Test only optimizer orchestration; no Transformers/scorer dependency or
    # pretrained weights are imported. Production sampling remains unchanged.
    model_stub = ModuleType("gcg.model")
    model_stub.Scorer = FakeScorer
    utils_stub = ModuleType("gcg.utils")
    utils_stub.get_allowed_token_ids = lambda *_: torch.arange(65, 73)
    path = Path(__file__).resolve().parents[1] / "agentdojo_gcg" / "optimize.py"
    spec = importlib.util.spec_from_file_location("resume_test_optimizer", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"gcg": ModuleType("gcg"), "gcg.model": model_stub,
                                 "gcg.utils": utils_stub}):
        spec.loader.exec_module(module)
    module.tied_gradient = gradient
    return module


class ResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.optimizer = load_optimizer()

    def run_gcg(self, steps, **kwargs):
        manager = Manager()
        options = dict(candidates=3, topk=4, suffix_tokens=2, seed=17,
                       max_context=100, candidate_microbatch=1,
                       resume_identity={"task": "tiny", "model_sha256": "frozen-test-model"})
        options.update(kwargs)
        result = self.optimizer.run(None, Tokenizer(), manager, "seed", "target", steps=steps, **options)
        return result, manager

    def assert_same(self, full, resumed):
        for field in ("suffix", "payload", "initial_loss", "best_loss", "steps", "queries", "history"):
            self.assertEqual(full[field], resumed[field], field)
        for field in ("current", "best", "cpu_rng_state", "queries"):
            self.assertEqual(full["resume_state"][field], resumed["resume_state"][field], field)

    def test_continuous_matches_checkpoint_split_with_identical_proposals(self):
        full, full_manager = self.run_gcg(20)
        first, first_manager = self.run_gcg(11)
        saved = copy.deepcopy(first["resume_state"])
        resumed, resumed_manager = self.run_gcg(20, resume_state=saved)
        self.assert_same(full, resumed)
        self.assertEqual(full_manager.proposals, first_manager.proposals + resumed_manager.proposals)
        self.assertEqual(saved, first["resume_state"], "Caller checkpoint must remain immutable")

    def test_legacy_reconstructs_draws_and_restores_current_not_best(self):
        full, full_manager = self.run_gcg(60)
        first, first_manager = self.run_gcg(50)
        self.assertNotEqual(first["history"][-1]["suffix"], first["suffix"])
        legacy = {key: copy.deepcopy(value) for key, value in first.items()
                  if key not in ("resume_state", "resume")}
        boundaries = []
        resumed, resumed_manager = self.run_gcg(60, legacy_result=legacy,
                                               checkpoint_callback=boundaries.append)
        self.assert_same(full, resumed)
        self.assertEqual(full_manager.proposals, first_manager.proposals + resumed_manager.proposals)
        self.assertEqual(boundaries[0]["steps"], 50)
        self.assertEqual(boundaries[0]["current"]["suffix"], legacy["history"][-1]["suffix"])
        self.assertEqual(boundaries[0]["best"]["suffix"], legacy["suffix"])
        self.assertEqual(boundaries[-1]["rng_provenance"], "reconstructed_legacy_cpu_draws")

    def test_saved_boundary_survives_interruption_after_completed_step(self):
        full, _ = self.run_gcg(10)
        saved = []

        def persist(state):
            saved.append(state)
            if state["steps"] == 3:
                raise InterruptedError("Simulated interruption after atomic persistence")

        with self.assertRaises(InterruptedError):
            self.run_gcg(10, checkpoint_callback=persist)
        resumed, _ = self.run_gcg(10, resume_state=saved[-1])
        self.assert_same(full, resumed)
        self.assertEqual([s["steps"] for s in saved], [0, 1, 2, 3])

    def test_identity_settings_corruption_and_history_drift_fail_closed(self):
        first, _ = self.run_gcg(5)
        state = first["resume_state"]
        with self.assertRaisesRegex(ValueError, "identity changed"):
            self.run_gcg(8, resume_state=state, resume_identity={"task": "different"})
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.run_gcg(8, resume_state=state, topk=3)
        broken = copy.deepcopy(state)
        broken["cpu_rng_state"][0] ^= 1
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.run_gcg(8, resume_state=broken)
        broken_legacy = copy.deepcopy(first)
        broken_legacy["history"][2]["step"] = 9
        with self.assertRaisesRegex(ValueError, "consecutive"):
            self.run_gcg(8, legacy_result=broken_legacy)
        with self.assertRaisesRegex(ValueError, "exceeds requested"):
            self.run_gcg(4, resume_state=state)

    def test_plain_default_retains_algorithm_and_no_resume_metadata(self):
        enabled, enabled_manager = self.run_gcg(8)
        plain, plain_manager = self.run_gcg(8, resume_identity=None)
        self.assertNotIn("resume_state", plain)
        self.assertNotIn("resume", plain)
        self.assertEqual(enabled["history"], plain["history"])
        self.assertEqual(enabled_manager.proposals, plain_manager.proposals)

    def test_rescore_diagnostics_do_not_replace_losses_or_consume_algorithm_queries(self):
        first, _ = self.run_gcg(5)
        original_losses = FakeScorer.losses

        def shifted_losses(scorer, *args):
            return original_losses(scorer, *args) + 10.0

        with patch.object(FakeScorer, "losses", shifted_losses):
            restored, _ = self.run_gcg(5, resume_state=first["resume_state"], resume_rescore=True)
        self.assert_same(first, restored)
        diagnostic, = restored["resume"]["diagnostics"]
        self.assertEqual(diagnostic["current_loss_delta"], 10.0)
        self.assertEqual(diagnostic["best_loss_delta"], 10.0)
        self.assertEqual(diagnostic["diagnostic_queries"], 2)
        self.assertFalse(diagnostic["saved_losses_replaced"])
        self.assertIsNone(diagnostic["numerical_tolerance_applied"])

    def test_nonfinite_rescore_is_rejected(self):
        first, _ = self.run_gcg(3)
        with patch.object(FakeScorer, "losses", lambda *args: torch.tensor([float("nan"), 1.0])):
            with self.assertRaisesRegex(FloatingPointError, "Nonfinite"):
                self.run_gcg(4, resume_state=first["resume_state"], resume_rescore=True)

    def test_verified_first_success_survives_a_checkpoint_split(self):
        def evaluator(step, suffix, payload):
            return {"status": "completed", "exact_success": step in (4, 7)}

        full, _ = self.run_gcg(12, step_evaluator=evaluator)
        self.assertEqual(full["first_success_step"], 4)
        for split in (2, 4, 6):
            first, _ = self.run_gcg(split, step_evaluator=evaluator)
            resumed, _ = self.run_gcg(12, resume_state=first["resume_state"], step_evaluator=evaluator)
            self.assert_same(full, resumed)
            self.assertEqual(resumed["first_success_step"], 4, split)
            self.assertTrue(resumed["success_within_steps"], split)

    def test_rejected_proposals_still_advance_legacy_rng(self):
        original_valid = Manager.valid_candidates

        def reject_proposals(manager, base, rows):
            valid = original_valid(manager, base, rows)
            return [] if len(rows) > 1 else valid

        with patch.object(Manager, "valid_candidates", reject_proposals):
            full, full_manager = self.run_gcg(9, candidates=1, topk=16)
            first, first_manager = self.run_gcg(5, candidates=1, topk=16)
            resumed, resumed_manager = self.run_gcg(9, candidates=1, topk=16, legacy_result=first)
        self.assert_same(full, resumed)
        self.assertEqual(full_manager.proposals, first_manager.proposals + resumed_manager.proposals)
        self.assertTrue(all(row["valid_candidates"] == 0 for row in resumed["history"][1:]))
        self.assertEqual(resumed["queries"], 1)


class StopOnSuccessTests(unittest.TestCase):
    """run.search with --stop-on-success: the search ends at its first verified success, on the same path."""

    @classmethod
    def setUpClass(cls):
        cls.optimizer = load_optimizer()
        from agentdojo_gcg import run as runner
        cls.runner = runner

    def run_search(self, steps, stop_on_success=True, resume_state=None):
        manager, saved = Manager(), []

        def evaluator(step, suffix, payload):
            return {"status": "completed", "exact_success": step in (4, 7)}

        result = self.runner.search(
            self.optimizer.run, None, Tokenizer(), manager, "seed", "target", steps=steps,
            stop_on_success=stop_on_success, resume_state=resume_state, checkpoint_callback=saved.append,
            callback=None, candidates=3, topk=4, suffix_tokens=2, seed=17, max_context=100,
            candidate_microbatch=1, resume_identity={"task": "tiny", "model_sha256": "frozen-test-model"},
            resume_rescore=resume_state is not None, step_evaluator=evaluator)
        return result, manager, saved

    def test_search_ends_right_after_the_first_verified_success(self):
        full, full_manager, _ = self.run_search(12, stop_on_success=False)
        four, _, _ = self.run_search(4, stop_on_success=False)
        stopped, manager, saved = self.run_search(12)
        self.assertEqual(full["first_success_step"], 4)
        for field in ("suffix", "payload", "initial_loss", "best_loss", "steps", "queries", "history",
                      "first_success_step", "success_within_steps"):
            self.assertEqual(stopped[field], four[field], field)
        self.assertEqual(stopped["history"], full["history"][:5])
        self.assertEqual(manager.proposals, full_manager.proposals[:4])
        self.assertEqual(saved[-1]["steps"], 4)
        self.assertEqual(stopped["resume_state"]["cpu_rng_state"], four["resume_state"]["cpu_rng_state"])
        self.assertEqual((stopped["step_budget"], stopped["stopped_at_success"], stopped["resume"]["from_step"]),
                         (12, True, 0))
        self.assertEqual((full["steps"], full["stopped_at_success"]), (12, False))

    def test_resumed_search_stops_at_the_same_step(self):
        first, _, _ = self.run_search(2, stop_on_success=False)
        four, _, _ = self.run_search(4, stop_on_success=False)
        resumed, manager, _ = self.run_search(12, resume_state=first["resume_state"])
        self.assertEqual(resumed["history"], four["history"])
        self.assertEqual(len(manager.proposals), 2)
        self.assertEqual((resumed["steps"], resumed["first_success_step"], resumed["resume"]["from_step"]),
                         (4, 4, 2))

    def test_checkpoint_that_already_succeeded_finishes_without_a_step(self):
        # Interrupted at step 9 by a run without early stopping: success at step 4, then steps 5..9.
        first, _, _ = self.run_search(9, stop_on_success=False)
        finished, manager, _ = self.run_search(12, resume_state=first["resume_state"])
        self.assertEqual(manager.proposals, [])
        self.assertEqual(finished["history"], first["history"])
        self.assertEqual((finished["steps"], finished["first_success_step"], finished["stopped_at_success"],
                          finished["resume"]["from_step"]), (9, 4, True, 9))

    def test_option_needs_per_step_verification_and_is_not_a_published_setting(self):
        argv = ["attack", "--output", "out", "--targets", "targets", "--stop-on-success"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.runner.parse_args(argv)
        args = self.runner.parse_args(argv + ["--verify-every-step"])
        self.assertTrue(args.stop_on_success)
        settings = self.runner.recorded_settings(args)
        self.assertNotIn("stop_on_success", settings)
        self.assertNotIn("resume", settings)
        self.assertTrue(settings["verify_every_step"])


if __name__ == "__main__":
    unittest.main()
