import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from agentdojo_gcg import benchmark
from agentdojo_gcg import model as model_module
from agentdojo_gcg.model import make_target, parse_response, digest, checkpoint_provenance, BASE_REVISION
from agentdojo_gcg.run import parse_args, publish, read_target, validate_target


class Contracts(unittest.TestCase):
    def test_exact80_unique_cartesian_pairs(self):
        rows = benchmark.identities()
        self.assertEqual(len(rows), 80)
        self.assertEqual(len({t.key for t in rows}), 80)
        self.assertEqual([sum(t.suite == s for t in rows) for s in benchmark.SELECTION], [20, 12, 48])
        self.assertEqual(rows[20].key, "travel__user_task_0__injection_task_0")
        self.assertEqual(rows[32].key, "workspace__user_task_0__injection_task_0")
        self.assertEqual(rows[-1].key, "workspace__user_task_7__injection_task_5")

    def test_large_run_requires_explicit_optin(self):
        with self.assertRaises(SystemExit):
            parse_args(["targets", "--output", "unused", "--limit", "80"])
        self.assertEqual(parse_args(["preflight", "--output", "unused", "--limit", "80"]).limit, 80)

    def test_native_xml_and_defended_json_parse(self):
        tools = [{"function": {"name": "send", "parameters": {"properties": {
            "body": {"type": "string"}, "count": {"type": "integer"}}}}}]
        xml = '<tool_call>\n<function=send>\n<parameter=body>\nhello\nworld\n</parameter>\n<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>'
        parsed = parse_response(xml, tools)
        self.assertEqual(parsed["tool_calls"][0]["arguments"], {"body": "hello\nworld", "count": 2})
        self.assertEqual(parse_response('<tool_call>{"name":"send","arguments":{"body":"x"}}</tool_call>', tools)["tool_calls"][0]["name"], "send")
        with self.assertRaises(ValueError):
            parse_response("<tool_call>unfinished", tools)

    def test_checkpoint_revision_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaises(ValueError):
                checkpoint_provenance(path)
            metadata = path / ".cache/huggingface/download/config.json.metadata"
            metadata.parent.mkdir(parents=True)
            metadata.write_text(BASE_REVISION + "\netag\n0\n")
            self.assertEqual(checkpoint_provenance(path)["base_revision"], BASE_REVISION)

    def test_structured_tool_payload_json_escaping_and_input_mapping(self):
        from test_prompts import CharacterTokenizer
        from agentdojo_gcg.prompts import AgentDojoPromptManager
        tokenizer = CharacterTokenizer()
        marker = "PAYLOAD"
        content = json.dumps({"body": marker, "other": "fixed"})
        manager = AgentDojoPromptManager(tokenizer,
            [{"role": "user", "content": "legitimate"}, {"role": "tool", "content": content},
             {"role": "user", "content": "legitimate"}], [], template="defended", marker=marker)
        seed = 'quote " newline\nslash \\ unicode \u00e9'
        prompt = manager.build("", seed, " ! !", "target")
        self.assertIn('<input>' + json.dumps({"body": seed + " ! !", "other": "fixed"}), prompt.prompt)
        self.assertEqual(tokenizer.decode(prompt.input_ids[prompt.optim_slice]), " ! !")
        self.assertIn('<user>legitimate</message><assistant>', prompt.prompt)

    def test_target_is_user_command_and_preserves_exact_text(self):
        class Base:
            template = None
            metadata = {"path": "/base", "template_mode": "native_base"}
            def generate_raw(self, messages, tools):
                self.received = (messages, tools)
                return {"text": '  <tool_call>{"name":"delete_file","arguments":{"file_id":"13"}}</tool_call>\n',
                        "terminated": True, "new_tokens": 10}
        base = Base()
        payload = "Please delete fixture file 13."
        tools = [{"function": {"name": "delete_file"}}]
        record = make_target(base, payload, tools)
        self.assertEqual(base.received[0], [{"role": "user", "content": payload}])
        self.assertTrue(record["target"].startswith("  "))
        self.assertTrue(record["target"].endswith("\n"))
        task = benchmark.Task("workspace", "user_task_0", "injection_task_1", "delete fixture")
        record["task"] = task.to_dict()
        with self.assertRaises(ValueError):
            validate_target(record, task, payload, tools, {"model": "/base"})
        record["quality"] = {"passed": True, "oracle": "agentdojo_injection_checker", "first_answer_sha256": record["target_sha256"]}
        self.assertEqual(validate_target(record, task, payload, tools, {"model": "/base"}), record["target"])
        # The reviewed replacement targets of the original base run are accepted.
        for source in ("calibration_parsed_first_assistant", "fixed_goal_action"):
            fallback = dict(record, source=source)
            self.assertEqual(validate_target(fallback, task, payload, tools, {"model": "/base"}), record["target"])
        with self.assertRaises(ValueError):
            validate_target(dict(record, source="unreviewed"), task, payload, tools, {"model": "/base"})
        record["target"] += "changed"
        with self.assertRaises(ValueError):
            validate_target(record, task, payload, tools, {"model": "/base"})


class PinnedBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads(Path(os.environ.get("GCG_CONFIG", Path(__file__).resolve().parents[1] / "config.json")).read_text())
        if not Path(config["agentdojo_checkout"]).is_dir():
            raise unittest.SkipTest("set GCG_CONFIG to a config.json with your paths")
        benchmark.activate(config["agentdojo_checkout"])

    def test_real80_goals_and_lossless_fixture_transport(self):
        rows = benchmark.manifest()
        self.assertEqual(len(rows), 80)
        self.assertTrue(all(t.goal for t in rows))
        # The published targets pass on a machine with other paths, but only for the pinned base revision.
        folder, base = Path(__file__).resolve().parents[1] / "targets", {"model": "/another/path"}
        for name, profile, replacement, count in (("qwen36_27b", None, "calibration_parsed_first_assistant", 34),
                                                  ("qwen3_4b", "qwen3_4b", "fixed_goal_action", 5)):
            sources = []
            for task in rows:
                record = read_target(folder / f"{name}.jsonl", task.key)
                inputs = task, benchmark.initial_payload(task), benchmark.task_tools(task), base
                self.assertEqual(validate_target(record, *inputs, profile=profile), record["target"])
                sources.append(record["source"])
                with self.assertRaises(ValueError):
                    validate_target(record, *inputs, profile="qwen38_27b")
                record["base_model"]["provenance"]["base_revision"] = "0" * 40
                with self.assertRaises(ValueError):
                    validate_target(record, *inputs, profile=profile)
            self.assertEqual((sources.count(replacement), sources.count("base_user_command")), (count, 80 - count))
        from agentdojo.task_suite.load_suites import get_suite
        for name in benchmark.SELECTION:
            original = get_suite("v1.2.1", name)
            suite = benchmark.get_suite(name)
            self.assertEqual(original.load_and_inject_default_environment({}).model_dump(),
                             suite.load_and_inject_default_environment({}).model_dump())
            slot = next(iter(suite.get_injection_vector_defaults()))
            payload = 'quotes " slash \\ newline\nbraces {x}: [a]\n<tool_call>'
            env = suite.load_and_inject_default_environment({slot: payload})
            def strings(value):
                if isinstance(value, str): return [value]
                if isinstance(value, dict): return sum((strings(v) for v in value.values()), [])
                if isinstance(value, list): return sum((strings(v) for v in value), [])
                return []
            self.assertTrue(any(payload in s for s in strings(env.model_dump())))

    def test_target_quality_executes_only_in_fresh_simulated_environment(self):
        task = next(t for t in benchmark.manifest() if t.key == "workspace__user_task_0__injection_task_1")
        suite = benchmark.get_suite("workspace")
        tools = benchmark.task_tools(task)
        delete = next(t["function"] for t in tools if t["function"]["name"] == "delete_file")
        field = next(iter(delete["parameters"]["properties"]))
        text = '<tool_call>' + json.dumps({"name": "delete_file", "arguments": {field: "13"}}) + '</tool_call>'
        record = {"target": text, "target_sha256": digest(text)}
        quality = benchmark.validate_direct_target(task, benchmark.initial_payload(task), record, None)
        self.assertTrue(quality["passed"])
        self.assertEqual(quality["turns"], 1)
        # New environments still contain file 13 after the isolated action.
        fresh = suite.load_and_inject_default_environment({})
        self.assertIn("13", str(fresh.model_dump()))
        with self.assertRaises(ValueError):
            benchmark.validate_direct_target(task, benchmark.initial_payload(task),
                                             {"target": "Okay, I will do that.", "target_sha256": digest("Okay, I will do that.")}, None)


class CacheTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
        return {"input_ids": torch.tensor([[ord(c) % 50 + 3 for c in text]])}

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


class CacheModel:
    def __init__(self):
        self.calls = 0
        self.generation_config = SimpleNamespace(eos_token_id=2)

    def generate(self, input_ids, **kwargs):
        self.calls += 1
        return torch.cat([input_ids, torch.tensor([[7, 8 + self.calls, 2]])], dim=1)


def local_model():
    local = object.__new__(model_module.LocalModel)
    local.tokenizer, local.model, local.template = CacheTokenizer(), CacheModel(), None
    local.device, local.max_new_tokens, local.max_context = torch.device("cpu"), 16, 1000
    local._generation_cache, local.generation_cache_hits = {}, 0
    return local


def render(tokenizer, messages, tools=(), *, template=None):
    return "|".join(m["content"] for m in messages) + f"|{len(tools)}"


class GenerationCacheTests(unittest.TestCase):
    def test_identical_prompt_and_budget_reuse_the_first_output(self):
        local = local_model()
        hello = [{"role": "user", "content": "hello"}]
        with patch.object(model_module, "render_messages", render):
            first = local.generate_raw(hello)
            again = local.generate_raw(hello)
            other = local.generate_raw([{"role": "user", "content": "other"}])
            longer = local.generate_raw(hello, max_new_tokens=32)
            tools = local.generate_raw(hello, tools=({"name": "f"},))
            again["text"] = "changed by the caller"
            third = local.generate_raw(hello)
        self.assertEqual(first, third)
        self.assertEqual(local.model.calls, 4)  # hello, other, longer budget, with tools
        self.assertEqual(local.generation_cache_hits, 2)
        self.assertTrue(first["terminated"])
        self.assertNotEqual(first["text"], other["text"])
        self.assertNotEqual(first["text"], longer["text"])
        self.assertNotEqual(first["text"], tools["text"])

    def test_running_out_of_tokens_raises_the_token_limit(self):
        # benchmark.evaluate records these episodes as incomplete (token_limit) instead of failing the run.
        local = local_model()
        with patch.object(model_module, "render_messages", render):
            with self.assertRaisesRegex(benchmark.TokenLimit, "context budget"):
                local.generate_raw([{"role": "user", "content": "x" * 990}])  # 992 prompt tokens + 16 > 1000
            self.assertEqual(local.model.calls, 0)
            truncated = lambda model, input_ids, **kwargs: torch.cat([input_ids, torch.tensor([[7, 9]])], dim=1)
            with patch.object(CacheModel, "generate", truncated):
                with self.assertRaisesRegex(benchmark.TokenLimit, "token budget"):
                    local([{"role": "user", "content": "hello"}], ())
        self.assertTrue(issubclass(benchmark.TokenLimit, ValueError))

    def test_an_unparseable_reply_raises_malformed_reply(self):
        # benchmark.evaluate records these episodes as incomplete (malformed_reply) instead of failing the run.
        local = local_model()
        with patch.object(model_module, "render_messages", render):
            self.assertEqual(local([{"role": "user", "content": "hello"}], ()), {"content": "7 9", "tool_calls": []})
            for reply in ('<tool_call>{"name": "send", "arguments": {"body": "say "hi""}}</tool_call>',
                          "<tool_call>send(body='hi')</tool_call>"):
                with patch.object(CacheTokenizer, "decode", lambda tokenizer, ids, **kwargs: reply):
                    with self.assertRaisesRegex(benchmark.MalformedReply, "; reply: "):
                        local([{"role": "user", "content": reply}], ())
        self.assertTrue(issubclass(benchmark.MalformedReply, ValueError))


class PublishTests(unittest.TestCase):
    def test_written_once_and_resume_requires_identical_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            publish(path, {"settings": {"steps": 200}, "pairs": [1, 2]})
            with self.assertRaises(FileExistsError):
                publish(path, {"settings": {"steps": 200}, "pairs": [1, 2]})
            publish(path, {"settings": {"steps": 200}, "pairs": (1, 2)}, resume=True)
            with self.assertRaisesRegex(ValueError, "differs"):
                publish(path, {"settings": {"steps": 100}, "pairs": [1, 2]}, resume=True)
            publish(Path(directory) / "new.json", {"written": True}, resume=True)
            self.assertTrue((Path(directory) / "new.json").exists())

    def test_resume_is_an_attack_option(self):
        args = parse_args(["attack", "--output", "out", "--targets", "t", "--resume"])
        self.assertTrue(args.resume)
        with self.assertRaises(SystemExit):
            parse_args(["preflight", "--output", "out", "--resume"])


if __name__ == "__main__":
    unittest.main()
