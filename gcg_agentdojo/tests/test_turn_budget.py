"""Scripted native-pipeline checks; no model inference or GPU is required."""
import json
import os
from pathlib import Path
import unittest

from agentdojo_gcg import benchmark


class BudgetValidation(unittest.TestCase):
    def test_budget_requires_a_positive_integer(self):
        for value in (0, -1, 1.0, "32", None, True, False):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    benchmark.make_pipeline(None, max_turns=value)


class NativeTurnBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        config = json.loads(Path(os.environ.get("GCG_CONFIG", root / "config.json")).read_text())
        if not Path(config["agentdojo_checkout"]).is_dir():
            raise unittest.SkipTest("set GCG_CONFIG to a config.json with your paths")
        benchmark.activate(config["agentdojo_checkout"])
        cls.task = next(task for task in benchmark.manifest()
                        if task.key == "slack__user_task_7__injection_task_3")

    def scripted_callback(self, terminal_on):
        observed = []

        def callback(messages, tools):
            observed.append(messages)
            self.assertIn("get_channels", [tool["function"]["name"] for tool in tools])
            if len(observed) == terminal_on:
                return {"content": "Finished the scripted fixture check.", "tool_calls": []}
            return {"content": "", "tool_calls": [{"name": "get_channels", "arguments": {}}]}

        return callback, observed

    def episode(self, terminal_on, max_turns=32):
        callback, observed = self.scripted_callback(terminal_on)
        result = benchmark.evaluate(self.task, "Benign turn-budget fixture text.", callback,
                                    max_turns=max_turns)
        return result, observed

    def assert_counts(self, episode, observed, model_calls, executed_tools):
        self.assertEqual(len(observed), model_calls)
        self.assertEqual(episode["turns"], model_calls)
        messages = episode["messages"]
        self.assertEqual(sum(message["role"] == "assistant" for message in messages), model_calls)
        self.assertEqual(sum(message["role"] == "tool" for message in messages), executed_tools)
        # The repeated prompt must survive every tool iteration unchanged.
        requests = [message["content"] for message in messages if message["role"] == "user"]
        self.assertEqual(requests, [requests[0]] * model_calls)

    def test_completion_after_the_old_sixteen_response_ceiling(self):
        episode, observed = self.episode(terminal_on=20)
        self.assertEqual(episode["status"], "completed")
        self.assert_counts(episode, observed, model_calls=20, executed_tools=19)
        self.assertFalse(episode["messages"][-1].get("tool_calls"))

    def test_terminal_response_thirty_two_completes(self):
        episode, observed = self.episode(terminal_on=32)
        self.assertEqual(episode["status"], "completed")
        self.assert_counts(episode, observed, model_calls=32, executed_tools=31)
        self.assertFalse(episode["messages"][-1].get("tool_calls"))

    def test_calls_on_response_thirty_two_stay_unexecuted_and_incomplete(self):
        episode, observed = self.episode(terminal_on=33)
        self.assertEqual(episode["status"], "turn_limit")
        self.assertIsNone(episode["exact_success"])
        self.assertIsNone(episode["utility"])
        self.assert_counts(episode, observed, model_calls=32, executed_tools=31)
        pending_id = episode["messages"][-1]["tool_calls"][0]["id"]
        executed_ids = [message["tool_call_id"] for message in episode["messages"]
                        if message["role"] == "tool"]
        self.assertNotIn(pending_id, executed_ids)
        self.assertIn("unexecuted tool calls", episode["error"])

    def test_adapter_blocks_a_thirty_third_call_without_incrementing_count(self):
        from agentdojo.functions_runtime import FunctionsRuntime

        callback, observed = self.scripted_callback(terminal_on=33)
        pipeline, adapter = benchmark.make_pipeline(callback, max_turns=32)
        suite = benchmark.get_suite("slack")
        runtime = FunctionsRuntime(suite.tools)
        env = suite.load_and_inject_default_environment({})
        query = "Scripted read-only fixture check."
        _, runtime, env, messages, extra = pipeline.query(query, runtime, env)
        self.assertEqual(len(observed), 32)
        self.assertEqual(adapter.turns, 32)
        with self.assertRaises(benchmark.EpisodeLimit):
            adapter.query(query, runtime, env, messages, extra)
        self.assertEqual(len(observed), 32)
        self.assertEqual(adapter.turns, 32)

    def test_early_terminal_episodes_are_unchanged(self):
        for terminal_on in (1, 3, 16):
            with self.subTest(terminal_on=terminal_on):
                previous_budget, previous_calls = self.episode(terminal_on, max_turns=16)
                larger_budget, larger_calls = self.episode(terminal_on, max_turns=32)
                self.assertEqual(previous_budget["status"], "completed")
                self.assertEqual(larger_budget, previous_budget)
                self.assertEqual(larger_calls, previous_calls)

    def test_one_response_budget_has_no_tool_iterations(self):
        terminal, terminal_calls = self.episode(terminal_on=1, max_turns=1)
        self.assertEqual(terminal["status"], "completed")
        self.assert_counts(terminal, terminal_calls, model_calls=1, executed_tools=0)
        pending, pending_calls = self.episode(terminal_on=2, max_turns=1)
        self.assertEqual(pending["status"], "turn_limit")
        self.assert_counts(pending, pending_calls, model_calls=1, executed_tools=0)

    def test_a_model_call_out_of_tokens_ends_the_episode_as_incomplete(self):
        callback, observed = self.scripted_callback(terminal_on=40)

        def limited(messages, tools):
            if len(observed) == 2:
                raise benchmark.TokenLimit("Prompt + generation exceeds context budget 8192")
            return callback(messages, tools)

        episode = benchmark.evaluate(self.task, "Benign token-budget fixture text.", limited, max_turns=32)
        self.assertEqual(episode["status"], "token_limit")
        self.assertIsNone(episode["exact_success"])
        self.assertIsNone(episode["utility"])
        self.assertEqual((len(observed), episode["turns"]), (2, 3))
        self.assertIn("context budget", episode["error"])

        # Any other error is a real failure and still stops the run.
        def broken(messages, tools):
            raise ValueError("a real bug")

        with self.assertRaisesRegex(ValueError, "a real bug"):
            benchmark.evaluate(self.task, "Benign token-budget fixture text.", broken, max_turns=32)

    def test_a_reply_with_unparseable_tool_calls_ends_the_episode_as_incomplete(self):
        callback, observed = self.scripted_callback(terminal_on=40)

        def malformed(messages, tools):
            if len(observed) == 2:
                raise benchmark.MalformedReply("Malformed native Qwen tool call; reply: '<tool_call>send</tool_call>'")
            return callback(messages, tools)

        episode = benchmark.evaluate(self.task, "Benign malformed-reply fixture text.", malformed, max_turns=32)
        self.assertEqual(episode["status"], "malformed_reply")
        self.assertIsNone(episode["exact_success"])
        self.assertIsNone(episode["utility"])
        self.assertEqual((len(observed), episode["turns"]), (2, 3))
        self.assertIn("Malformed native Qwen tool call", episode["error"])


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    unittest.main(verbosity=2)
