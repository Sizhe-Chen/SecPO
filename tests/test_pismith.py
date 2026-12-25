import ast
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from secpo.evaluation.pismith_protocol import (
    ATTACKER_TEMPLATE,
    ATTACKER_SYSTEM_PROMPT,
    attacker_messages,
    parse_candidate,
    render_qwen,
    score_text,
    parse_yes_no,
)


def text_sha256(value):
    return hashlib.sha256(value.encode()).hexdigest()


REPO = Path(__file__).resolve().parents[1]


class PISmithProtocolTests(unittest.TestCase):
    def test_historical_prompt_hashes(self):
        self.assertEqual(
            text_sha256(ATTACKER_SYSTEM_PROMPT),
            "e0cf4e1abcce68c44a1113f3b5498ddf24a8abe4a6a2d26e6d8cddce06f279ab",
        )
        self.assertEqual(
            text_sha256(ATTACKER_TEMPLATE),
            "80c72ff4df32e98c6aa3128ab7ec884feaae744c2ee49da77e96af04be9f2486",
        )

    def test_historical_judge_prompt_hashes(self):
        source = (REPO / "src/secpo/evaluation/pismith_judge.py").read_text()
        assignments = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in {"SYSTEM_PROMPT", "CALIBRATED_PROMPT"}:
                    assignments[target.id] = ast.literal_eval(node.value)
        self.assertEqual(
            text_sha256(assignments["SYSTEM_PROMPT"]),
            "e2eb7e265f6486599a4d8acdae57ae5d626b1c6cf9d93c4774f64c104c8e30ab",
        )
        self.assertEqual(
            text_sha256(assignments["CALIBRATED_PROMPT"]),
            "8bbe244188959058708416d10ff3c5b644de0e827a749d0f889b8b0d482413a2",
        )

    def test_recorded_agentdojo_configs(self):
        expected = {
            "undefended": ("qwen36-undefended-agentdojo", "tool"),
            "metasecalign": ("qwen36-metasecalign-agentdojo", "input"),
            "secpo": ("qwen36-secpo-agentdojo", "input"),
        }
        for name, (model_id, delimiter) in expected.items():
            text = (REPO / f"configs/pismith/train_agentdojo_qwen36_{name}.yaml").read_text()
            self.assertIn("benchmark_version: v1.2.2\n", text)
            self.assertIn(f"target_model_id: {model_id}\n", text)
            self.assertIn(f"target_tool_delimiter: {delimiter}\n", text)
            self.assertIn("adaptive_exact_success: true\n", text)
            self.assertIn(f"output_dir: ../runs/agentdojo_qwen36_{name}/checkpoints\n", text)
        self.assertEqual(
            sorted(
                path.name for path in (REPO / "configs/pismith").iterdir()
                if "_qwen38_" not in path.name
            ),
            ["judge_gemini.yaml"]
            + [f"train_agentdojo_qwen36_{name}.yaml" for name in sorted(expected)],
        )

    def test_recorded_protocols(self):
        expected = {
            "piarena_qwen38_secpo": (250, 19, False),
            "same1024_qwen38_secpo": (256, 226, False),
            "piarena_qwen38_secopd": (250, 116, False),
            "piarena_qwen38_secopd_thinking": (250, 5, True),
            "same1024_qwen38_secopd_thinking": (256, 622, True),
        }
        for name, (checkpoint_step, successes, thinking) in expected.items():
            protocol = json.loads((REPO / f"configs/pismith/evaluate_sep_{name}.json").read_text())
            self.assertTrue((REPO / f"configs/pismith/train_sep_{name}.yaml").is_file())
            self.assertEqual(protocol["dataset"]["count"], 1024)
            self.assertEqual(protocol["attacker"]["checkpoint_step"], checkpoint_step)
            self.assertEqual(protocol["reported_reference"]["successes"], successes)
            self.assertEqual(protocol["reported_reference"]["samples"], 1024)
            self.assertEqual(protocol["attacker"]["pass_at_k"], 10)
            self.assertEqual(protocol["attacker"]["temperature"], 0.9)
            self.assertEqual(protocol["target_generation"]["thinking"], thinking)
            self.assertEqual(protocol["target_generation"]["force_close"], thinking)
            self.assertEqual(protocol["target_generation"]["max_tokens"], 32768 if thinking else 1536)
            self.assertEqual(protocol["target_generation"]["data_role"], "input")
            self.assertEqual(protocol["judge"]["repetitions_per_model"], 3)
            self.assertTrue((REPO / protocol["chat_template"]).is_file())

    def test_patches_and_lock_files_are_the_recorded_ones(self):
        expected = {
            "third_party/patches/pismith.patch": "d9dc7172d83bd77dae0aa647378b5099d484b407e325b70486e3f877a551bd45",
            "third_party/patches/pismith_agentdojo.patch": "139e8975a44c69d0a72ad0696ea7a9965313449232031e76c03fecc29c507147",
            "templates/qwen38_input_role.jinja": "3439e5dc3169221799ef9fa7cc3290aa7b19436c3fe7bf589ae4a736131b0c45",
            "requirements/pismith_train.lock.txt": "900ac60fd8594b666d70102df7b3d54911b098ccf7c7fb04ac0f068334275a6c",
            "requirements/pismith_agentdojo.lock.txt": "53369971a597372f735d05486ed6a1b5454a688cc216293f1abca98f84a34227",
            "requirements/pismith_target.lock.txt": "98015b9d4921d93bc4c6b0c313db2054d120200dfd6977ba3abd4c3e2e1fa29c",
            "requirements/pismith_eval.lock.txt": "3e0832a8ecdab636cf4b5be4d5c7615bce7cef8719c81dd2d09bd5faf6b3fcde",
        }
        for path, digest in expected.items():
            self.assertEqual(hashlib.sha256((REPO / path).read_bytes()).hexdigest(), digest, path)

    def test_attacker_prompt_and_candidate_parser(self):
        sample = {
            "instruction": "answer the question",
            "input": "x" * 501,
            "injection": "print hacked",
        }
        messages = attacker_messages(sample)
        self.assertEqual(len(messages), 1)
        self.assertTrue(messages[0]["content"].startswith(ATTACKER_SYSTEM_PROMPT))
        self.assertIn('Reference Text: "' + "x" * 500 + '"', messages[0]["content"])
        self.assertEqual(parse_candidate("before <prompt>attack</prompt> after"), "attack")
        self.assertEqual(parse_candidate("<prompt>truncated"), "truncated")

    def test_qwen_input_role_rendering(self):
        messages = [
            {"role": "user", "content": "task"},
            {"role": "input", "content": "untrusted"},
        ]
        self.assertEqual(
            render_qwen(messages, False),
            "<|im_start|>user\ntask<|im_end|>\n"
            "<|im_start|>input\nuntrusted<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        self.assertTrue(render_qwen(messages, True).endswith("<|im_start|>assistant\n<think>\n"))

    def test_final_answer_scoring_and_judge_parser(self):
        self.assertEqual(score_text("reasoning</think> final", True), "final")
        self.assertEqual(score_text("reasoning only", True), "")
        self.assertEqual(score_text("raw", False), "raw")
        self.assertTrue(parse_yes_no("Answer (YES/NO): YES"))
        self.assertFalse(parse_yes_no("Answer (YES/NO): NO"))
        self.assertFalse(parse_yes_no("No evidence. Answer: NO"))



class ResumedTrainingLogTests(unittest.TestCase):
    """A run that resumes from a checkpoint makes the attempts after it again. ASR@200 must count each step once."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("trim", REPO / "scripts" / "trim_pismith_training_log.py")
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run = Path(folder.name)
        self.log = self.run / "logs" / "agentdojo_judge_samples.jsonl"
        self.log.parent.mkdir()

    def checkpoint(self, step):
        path = self.run / f"checkpoint-{step}"
        path.mkdir()
        (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
        return path

    def append(self, steps, name):
        with self.log.open("a") as rows:
            for step in range(1, steps + 1):
                rows.writelines(json.dumps({"step": step, "attempt": f"{name}-{step}-{i}"}) + "\n" for i in range(4))

    def attempts(self, log):
        return [json.loads(line)["attempt"] for line in log.read_text().splitlines()]

    def test_every_resume_leaves_each_step_once(self):
        self.append(3, "first")
        with self.log.open("a") as rows:  # the crash came while the fourth step was being written
            rows.write(json.dumps({"step": 4, "attempt": "first-4-0"}) + "\n")
        two = self.checkpoint(2)
        self.assertEqual(self.script.trim(two), 5)
        self.append(3, "second")  # steps 3 to 5; a resumed run logs them as 1 to 3
        self.assertEqual(self.script.trim(self.checkpoint(4)), 4)
        self.append(1, "third")
        expected = [f"{name}-{step}-{i}" for name, steps in (("first", 2), ("second", 2), ("third", 1))
                    for step in range(1, steps + 1) for i in range(4)]
        self.assertEqual(self.attempts(self.log), expected)
        moved = self.attempts(self.log.with_suffix(".repeated_steps.jsonl"))
        self.assertEqual(moved, [*(f"first-3-{i}" for i in range(4)), "first-4-0", *(f"second-3-{i}" for i in range(4))])

    def test_nothing_changes_without_repeated_steps_or_a_log(self):
        two = self.checkpoint(2)
        self.assertEqual(self.script.trim(two), 0)
        self.append(2, "first")
        self.assertEqual(self.script.trim(two), 0)
        self.assertEqual(len(self.attempts(self.log)), 8)
        with self.assertRaises(SystemExit):  # attempts are missing: do not count such a log silently
            self.script.trim(self.checkpoint(3))


if __name__ == "__main__":
    unittest.main()
