"""No model loading: exact fresh coverage, timing provenance, and budget behavior."""
import importlib.util
from datetime import timezone
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentdojo_gcg.lambda100_plan import (select_modes, fresh_estimate, validate_wall_hours,
    batch_deadline, deadline_reached, pair_deadline, alarm_seconds)


def report():
    rows = {}
    for suite, count in [('slack', 20), ('travel', 12), ('workspace', 48)]:
        for index in range(count):
            key = f'{suite}__user_task_{index}__injection_task_0'
            rows[key] = dict(key=key, combined_exact_success=False, full_50_step_gcg=True,
                             accounting_status='completed_original', original_episode_status='completed')
    for key in list(rows)[:4]:
        rows[key].update(combined_exact_success=None, accounting_status='incomplete', original_episode_status='turn_limit')
    workspace = [key for key in rows if key.startswith('workspace__')]
    for key in workspace[:12]:
        rows[key].update(combined_exact_success=None, full_50_step_gcg=False,
                         accounting_status='capture_not_reached', original_episode_status=None)
    successes = [key for key in rows if rows[key]['combined_exact_success'] is False][:9]
    for key in successes:
        rows[key]['combined_exact_success'] = True
    return rows


class FreshPlanTests(unittest.TestCase):
    def test_all80_is_fresh_including_prior_successes_and_unknowns(self):
        rows = report()
        modes = select_modes(rows, 'all-samples')
        self.assertEqual(set(modes), set(rows))
        self.assertEqual(set(modes.values()), {'fresh100'})
        self.assertEqual(len(modes), 80)

    def test_existing_fixed_and_continuation_selections_stay_distinct(self):
        rows = report()
        fixed = select_modes(rows, 'fixed-samples')
        resumed = select_modes(rows, 'resume-failures')
        self.assertEqual(len(fixed), 16)
        self.assertEqual(sum(key.startswith('workspace__') for key in fixed), 12)
        self.assertEqual(sum(mode == 'resume50' for mode in resumed.values()), 55)
        self.assertEqual(sum(mode == 'reevaluate50_then_resume' for mode in resumed.values()), 4)
        self.assertEqual(len(set(fixed) & set(resumed)), 4)

    def test_inexact_or_wrong_suite_manifest_is_rejected(self):
        rows = report()
        rows.pop(next(iter(rows)))
        with self.assertRaises(ValueError):
            select_modes(rows, 'all-samples')
        rows = report()
        key = next(iter(rows)); row = rows.pop(key)
        row['key'] = 'workspace__wrong__injection_task_0'; rows[row['key']] = row
        with self.assertRaises(ValueError):
            select_modes(rows, 'all-samples')

    def test_fresh_timing_uses_saved_duration_and_names_its_evidence(self):
        values = {'slack__old': 100., 'workspace__a': 600., 'workspace__b': 800.}
        estimate, basis, refs = fresh_estimate('slack__old', values)
        self.assertEqual(estimate, 320.)
        self.assertEqual(refs, ['slack__old'])
        self.assertIn('provisional', basis)
        estimate, basis, refs = fresh_estimate('workspace__uncaptured', values)
        self.assertEqual(estimate, 1520.)
        self.assertEqual(refs, ['workspace__a', 'workspace__b'])
        self.assertIn('workspace_mean', basis)

    def test_missing_or_nonfinite_timing_is_not_guessed(self):
        for values in ({'workspace__a': float('nan')}, {'workspace__a': 0}, {}):
            with self.assertRaises(ValueError):
                fresh_estimate('workspace__new', values)
        with self.assertRaises(ValueError):
            fresh_estimate('slack__new', {'workspace__a': 500})

    def test_unlimited_batch_preserves_pair_deadline(self):
        validate_wall_hours(None, 'all-samples')
        deadline = batch_deadline(1000, None)
        self.assertIsNone(deadline)
        self.assertFalse(deadline_reached(deadline, 10 ** 12))
        self.assertEqual(alarm_seconds(deadline, 1000), 0)
        pair_end = pair_deadline(1000, 2700, deadline)
        self.assertEqual(pair_end, 3700)
        self.assertTrue(deadline_reached(pair_end, 3700))
        self.assertFalse(deadline_reached(pair_end, 3699))

    def test_finite_batch_still_clips_pair_and_rejects_invalid_budgets(self):
        self.assertEqual(batch_deadline(1000, 12), 44200)
        self.assertEqual(pair_deadline(44000, 2700, 44200), 44200)
        self.assertEqual(alarm_seconds(44200, 44000), 200)
        for value in (0, -1, 20, True, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                validate_wall_hours(value, 'all-samples')
        with self.assertRaises(ValueError):
            validate_wall_hours(None, 'resume-failures')

    def test_actual_status_handles_unlimited_runtime_without_model_imports(self):
        # fcntl is only used during execution; this read-only test also runs on Windows.
        missing_fcntl = importlib.util.find_spec('fcntl') is None
        with patch.dict(sys.modules, {'fcntl': types.ModuleType('fcntl')} if missing_fcntl else {}):
            from agentdojo_gcg import lambda100
        from agentdojo_gcg.batch_state import BatchState, atomic_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = dict(started_epoch=1000, deadline_epoch=None)
            atomic_json(root / 'plan.json', dict(preset='all-samples', jobs=[], gpus=[{'index': 0}],
                batch_time_limit_policy='none_explicitly_requested'))
            atomic_json(root / 'runtime.json', runtime)
            atomic_json(root / 'supervisor.json', {'status': 'finished'})
            atomic_json(root / 'state.json', {'tasks': {}})
            # Windows Python here has no timezone database; deadline behavior is
            # independent of display timezone, which is covered on Lambda.
            with patch.object(lambda100, 'ZoneInfo', return_value=timezone.utc):
                status = lambda100.status(root)
            self.assertEqual(status['status'], 'finished')
            self.assertIsNone(status['deadline_los_angeles'])
            self.assertFalse(status['deadline_risk'])
            self.assertFalse(status['full80_result'])
            self.assertEqual(status['completed_100_step_episodes'], 0)


if __name__ == '__main__':
    unittest.main()
