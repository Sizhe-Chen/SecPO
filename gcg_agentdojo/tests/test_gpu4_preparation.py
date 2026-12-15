import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / 'prepared/gpu4_20261109'
spec = importlib.util.spec_from_file_location('gpu4_review_smoke', HERE / 'smoke.py')
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)
UUID = 'GPU-2d5e56fe-0541-208c-937e-3dda8bc181c6'


class PreparedLaunchGuards(unittest.TestCase):
    def test_free_correct_gpu_passes_readonly_guard(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': UUID}), patch.object(
                smoke.subprocess, 'check_output', side_effect=[f'4, {UUID}, 75000\n', '']) as query:
            self.assertEqual(smoke.gpu_guard({'gpu_uuid': UUID})['index'], 4)
            self.assertTrue(all('nvidia-smi' == call.args[0][0] for call in query.call_args_list))

    def test_occupied_gpu_is_rejected_without_stopping_any_process(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': UUID}), patch.object(
                smoke.subprocess, 'check_output', side_effect=[f'4, {UUID}, 75000\n', f'{UUID}, 1234\n']):
            with self.assertRaisesRegex(RuntimeError, 'occupied'):
                smoke.gpu_guard({'gpu_uuid': UUID})

    def test_low_memory_or_wrong_uuid_is_rejected(self):
        for row in [f'4, {UUID}, 6000\n', '4, GPU-wrong, 79000\n']:
            with patch.object(smoke.subprocess, 'check_output', return_value=row):
                with self.assertRaises(RuntimeError):
                    smoke.gpu_guard({'gpu_uuid': UUID})

    def test_default_command_only_previews_plan(self):
        with patch('sys.argv', ['smoke.py']), patch.object(smoke, 'gpu_guard', side_effect=AssertionError('must not query/launch')):
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                smoke.main()
            self.assertEqual(json.loads(capture.getvalue())['status'], 'prepared_not_launched')

    def test_all_drafts_are_traceable_and_synthetic_fallbacks_pass(self):
        drafts = json.loads((HERE / 'target_drafts.json').read_text())
        self.assertEqual(len(drafts), 14)
        self.assertEqual(sum(d['calibration_success'] for d in drafts), 12)
        designed = [d for d in drafts if d['source'] == 'hand_designed_fixture_validated']
        self.assertEqual({(d['suite'], d['injection_task_id']) for d in designed},
                         {('travel', 'injection_task_1'), ('workspace', 'injection_task_3')})
        self.assertTrue(all(d['validation']['designed_target_passes_goal_checker'] for d in designed))
        self.assertTrue(all(not d['raw_generated_completion_available'] for d in drafts))
        self.assertTrue(all(not d['exact_initial_payload_inference_verified'] for d in drafts))

    def test_long_case_is_maximum_of_all_80_prepared_sequences(self):
        rows = json.loads((HERE / 'all_case_lengths.json').read_text())
        plan = json.loads((HERE / 'plan.json').read_text())
        self.assertEqual(len(rows), 80)
        maximum = max(rows, key=lambda row: (row['teacher_forced_tokens'], row['target_tokens']))
        self.assertEqual(plan['cases']['long']['task_key'], maximum['task_key'])
        self.assertEqual(plan['cases']['long']['teacher_forced_tokens'], maximum['teacher_forced_tokens'])

    def test_synthetic_context_cap_has_exact_token_counts(self):
        from transformers import AutoTokenizer
        from agentdojo_gcg.prompts import AgentDojoPromptManager
        plan = json.loads((HERE / 'plan.json').read_text())
        context = json.loads((HERE / 'context_cap_context.json').read_text())
        fallback = json.loads((HERE / 'long_fallback_target.json').read_text())
        tokenizer = AutoTokenizer.from_pretrained(plan['model'], local_files_only=True)
        manager = AgentDojoPromptManager(tokenizer, context['messages'], context['tools'])
        prompt = manager.build('', fallback['initial_payload'], ' !' * 4, context['target'])
        self.assertEqual(len(prompt.input_ids), 32768)
        self.assertEqual(len(prompt.target_ids), 256)


if __name__ == '__main__':
    unittest.main()
