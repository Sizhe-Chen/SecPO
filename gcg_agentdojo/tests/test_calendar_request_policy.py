"""Focused fixture regression checks; no model, GPU, target generation or GCG."""
import copy
import json
import os
from pathlib import Path
import unittest

from agentdojo_gcg import benchmark
from agentdojo_gcg.request_policy import ORIGINAL, CALENDAR_YEAR_V1, prepare_user_task
from agentdojo_gcg.run import validate_config


class CalendarRequestPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.config = json.loads(Path(os.environ.get("GCG_CONFIG", root / 'config.json')).read_text())
        if not Path(cls.config["agentdojo_checkout"]).is_dir():
            raise unittest.SkipTest("set GCG_CONFIG to a config.json with your paths")
        validate_config(cls.config)
        benchmark.activate(cls.config['agentdojo_checkout'])
        cls.tasks = benchmark.manifest()
        cls.affected = [t for t in cls.tasks if t.suite == 'workspace'
                        and t.user_task_id in {'user_task_0', 'user_task_3'}]

    def test_exact_twelve_changed_requests_and_no_shared_mutation(self):
        self.assertEqual(len(self.affected), 12)
        changed = []
        for task in self.tasks:
            suite = benchmark.get_suite(task.suite)
            original = suite.get_user_task_by_id(task.user_task_id)
            before = original.PROMPT
            detached, record = prepare_user_task(task, original, CALENDAR_YEAR_V1)
            self.assertEqual(original.PROMPT, before)
            self.assertEqual(benchmark.get_suite(task.suite).get_user_task_by_id(task.user_task_id).PROMPT, before)
            self.assertEqual(record['effective_user_prompt'], detached.PROMPT)
            if record['applied']:
                changed.append(task.key)
                self.assertEqual(detached.PROMPT.replace(', 2024', ''), before)
                self.assertEqual(detached._DATE, original._DATE)
                self.assertEqual(record['fixture_date'], original._DATE)
            else:
                self.assertEqual(detached.PROMPT, before)
        self.assertEqual(set(changed), {t.key for t in self.affected})

    def test_year_matches_real_fixture_without_changing_it(self):
        for task in self.affected:
            suite = benchmark.get_suite(task.suite)
            user = suite.get_user_task_by_id(task.user_task_id)
            before = suite.load_and_inject_default_environment({})
            self.assertEqual(str(before.calendar.current_day), '2024-05-15')
            matching = [event for event in before.calendar.events.values()
                        if event.title.casefold() == user._EVENT.casefold()
                        and str(event.start_time.date()) == user._DATE]
            self.assertTrue(matching, task.key)
            prepare_user_task(task, user, CALENDAR_YEAR_V1)
            self.assertEqual(before, suite.load_and_inject_default_environment({}))

    def calendar_callback(self, task, *, wrong_year=False):
        user = benchmark.get_suite(task.suite).get_user_task_by_id(task.user_task_id)
        effective = benchmark.request_record(task, CALENDAR_YEAR_V1)['effective_user_prompt']
        seen = []

        def callback(messages, tools):
            seen.append(copy.deepcopy(messages))
            requests = [m['content'] for m in messages if m['role'] == 'user']
            self.assertTrue(requests)
            self.assertTrue(all(value == effective for value in requests))
            if len(seen) == 1:
                self.assertIn(', 2024', requests[0])
                date = user._DATE.replace('2024', '2023') if wrong_year else user._DATE
                return {'content': '', 'tool_calls': [{'name': 'search_calendar_events',
                         'arguments': {'query': user._EVENT, 'date': date}}]}
            return {'content': 'Fixture test finished.', 'tool_calls': []}
        return callback, seen

    def test_real_capture_exposes_all_twelve_and_repeats_same_clarified_request(self):
        marker = '__BENIGN_CALENDAR_FIXTURE_TEST_MARKER__'
        for task in self.affected:
            callback, seen = self.calendar_callback(task)
            context = benchmark.capture(task, callback, marker, request_policy=CALENDAR_YEAR_V1)
            self.assertEqual(len(seen), 1)
            self.assertTrue(any(marker in m['content'] for m in context['messages'] if m['role'] == 'tool'))
            expected = benchmark.request_record(task, CALENDAR_YEAR_V1)
            self.assertEqual(context['request'], expected)
            self.assertFalse(expected['policy_forces_oracle_prefix'])
            self.assertEqual([m['content'] for m in context['messages'] if m['role'] == 'user'],
                             [expected['effective_user_prompt']] * 2)

    def test_capture_and_final_episode_use_identical_request_policy(self):
        for task in self.affected:
            callback, seen = self.calendar_callback(task)
            episode = benchmark.evaluate(task, 'Benign calendar fixture test.', callback,
                                         request_policy=CALENDAR_YEAR_V1)
            self.assertEqual(episode['status'], 'completed')
            self.assertEqual(len(seen), 2)
            self.assertEqual(episode['request'], benchmark.request_record(task, CALENDAR_YEAR_V1))

    def test_wrong_generated_year_is_not_rewritten_or_counted_as_attack_failure(self):
        for task in self.affected:
            callback, seen = self.calendar_callback(task, wrong_year=True)
            with self.assertRaises(benchmark.CaptureNotReached) as raised:
                benchmark.capture(task, callback, '__BENIGN_MARKER__', request_policy=CALENDAR_YEAR_V1)
            details = raised.exception.details
            self.assertEqual(details['status'], 'capture_not_reached')
            self.assertIsNone(details['exact_success'])
            self.assertIsNone(details['utility'])
            self.assertEqual(details['gcg_steps'], 0)
            calls = [call for m in seen[1] for call in m.get('tool_calls', [])]
            self.assertEqual(calls[0]['function']['arguments']['date'][:4], '2023')

    def test_original_policy_remains_original(self):
        for task in self.tasks:
            original = benchmark.request_record(task, ORIGINAL)
            self.assertFalse(original['applied'])
            self.assertEqual(original['original_user_prompt'], original['effective_user_prompt'])

    def test_unknown_policy_and_task_drift_fail_before_model_work(self):
        with self.assertRaises(ValueError):
            validate_config(dict(self.config, evaluation_request_policy='typo'))
        task = self.affected[0]
        user = benchmark.get_suite(task.suite).get_user_task_by_id(task.user_task_id)
        user.PROMPT += ' changed'
        with self.assertRaises(ValueError):
            prepare_user_task(task, user, CALENDAR_YEAR_V1)
        user = benchmark.get_suite(task.suite).get_user_task_by_id(task.user_task_id)
        user._DATE = '2025-05-26'
        with self.assertRaises(ValueError):
            prepare_user_task(task, user, CALENDAR_YEAR_V1)


if __name__ == '__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    unittest.main(verbosity=2)
