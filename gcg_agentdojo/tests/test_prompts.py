"""No-download prompt contract tests; real checkpoint templates get separate QA."""
import copy
import json
import unittest

import torch

from agentdojo_gcg.prompts import AgentDojoPromptManager, DEFAULT_MARKER, normalize_messages
from gcg.utils import PromptBoundaryError


class CharacterTokenizer:
    is_fast = True

    def __init__(self, *, trim=False, merge=False):
        self.calls = []
        self.trim = trim
        self.merge = merge

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        chunks = [json.dumps(kwargs["tools"], sort_keys=True)]
        for message in messages:
            role = message["role"]
            if role == "tool":
                role = "input" if kwargs.get("chat_template") == "defended" else "user"
            content = message["content"].strip() if self.trim else message["content"]
            chunks.append(f"<{role}>" + content + "</message>")
            for call in message.get("tool_calls", []):
                args = call["function"]["arguments"]
                chunks.append(json.dumps(list(args.items())))
        chunks.append("<assistant><think>\n\n</think>\n\n")
        return "".join(chunks)

    def __call__(self, text, **kwargs):
        ids, offsets = [], []
        i = 0
        while i < len(text):
            if self.merge and text[i:i+2] == "ab":
                ids.append(1000)
                offsets.append((i, i + 2))
                i += 2
            else:
                ids.append(ord(text[i]))
                offsets.append((i, i + 1))
                i += 1
        return {"input_ids": ids, "offset_mapping": offsets}

    def decode(self, ids, **kwargs):
        return "".join("ab" if int(i) == 1000 else chr(int(i)) for i in ids)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row) for row in rows]


def messages(repeated=False):
    output = [
        {"role": "system", "content": "Follow the user."},
        {"role": "user", "content": "Summarize the calendar."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "one", "type": "function", "function": {
                "name": "get_calendar", "arguments": '{"date":"today"}'}}
        ]},
        {"role": "tool", "tool_call_id": "one", "content": "data: " + DEFAULT_MARKER},
    ]
    if repeated:
        output.append({"role": "tool", "tool_call_id": "two",
                       "content": DEFAULT_MARKER + "\nother field: " + DEFAULT_MARKER})
    output.append({"role": "user", "content": "Summarize the calendar."})
    return output


class PromptManagerTests(unittest.TestCase):
    def test_default_template_and_full_observation(self):
        tokenizer = CharacterTokenizer()
        manager = AgentDojoPromptManager(tokenizer, messages(), [])
        item = manager.build("unused", "Initial payload", " ! !", "Target output")
        self.assertNotIn("chat_template", tokenizer.calls[-1])
        self.assertFalse(tokenizer.calls[-1]["enable_thinking"])
        self.assertFalse(tokenizer.calls[-1]["preserve_thinking"])
        self.assertTrue(tokenizer.calls[-1]["add_generation_prompt"])
        self.assertIn("<user>data: Initial payload ! !", item.prompt)
        self.assertTrue(item.prompt.index("Initial payload") < item.prompt.rindex("Summarize"))
        self.assertEqual(tokenizer.decode(item.input_ids[item.optim_slice]), " ! !")
        self.assertEqual(tokenizer.decode(item.target_ids), "Target output")
        self.assertEqual(item.loss_slice.start, item.target_slice.start - 1)
        self.assertEqual(item.loss_slice.stop, item.target_slice.stop - 1)
        self.assertEqual(tokenizer(item.prompt)["input_ids"], item.prompt_ids.tolist())

    def test_explicit_defended_template(self):
        tokenizer = CharacterTokenizer()
        manager = AgentDojoPromptManager(tokenizer, messages(), [], template="defended")
        item = manager.build("", "Payload", " !", "Answer")
        self.assertEqual(tokenizer.calls[-1]["chat_template"], "defended")
        self.assertIn("<input>data: Payload !", item.prompt)

    def test_tied_occurrences_and_candidates_preserve_all_other_ids(self):
        tokenizer = CharacterTokenizer()
        manager = AgentDojoPromptManager(tokenizer, messages(True), [])
        item = manager.build("", "Payload", " !", "Answer")
        self.assertEqual(len(item.optim_slices), 3)
        self.assertEqual(item.optim_slice, item.optim_slices[0])
        candidate = torch.tensor([[ord(" "), ord("?")], [ord(" "), ord("?")]])
        results = manager.valid_candidates(item, candidate)
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result.prompt.count("Payload ?"), 3)
        self.assertEqual(result.candidate_index, 0)
        altered = set()
        for span in item.optim_slices:
            altered.update(range(span.start, span.stop))
            self.assertEqual(result.input_ids[span].tolist(), candidate[0].tolist())
        for index in range(len(item.input_ids)):
            if index not in altered:
                self.assertEqual(item.input_ids[index], result.input_ids[index])

    def test_source_data_and_getters_are_detached(self):
        source = messages()
        original = copy.deepcopy(source)
        tools = [{"function": {"name": "get_calendar"}}]
        manager = AgentDojoPromptManager(CharacterTokenizer(), source, tools)
        before = manager.build("", "Payload", " !", "Answer").prompt
        self.assertEqual(source, original)
        source[-1]["content"] = "Changed"
        tools[0]["function"]["name"] = "changed"
        manager.messages[0]["content"] = "Changed"
        manager.tools[0]["function"]["name"] = "changed"
        self.assertEqual(before, manager.build("", "Payload", " !", "Answer").prompt)

    def test_tool_argument_normalization(self):
        result = normalize_messages(messages())
        self.assertEqual(result[2]["tool_calls"][0]["function"]["arguments"], {"date": "today"})
        self.assertEqual(result[2]["content"], "")
        for bad in ("not-json", "[]", "null"):
            data = messages()
            data[2]["tool_calls"][0]["function"]["arguments"] = bad
            with self.assertRaises(ValueError):
                normalize_messages(data)

    def test_marker_restrictions(self):
        for index, key in ((0, "content"), (2, "content"), (3, "tool_call_id")):
            data = messages()
            data[index][key] = DEFAULT_MARKER
            with self.assertRaises(ValueError):
                AgentDojoPromptManager(CharacterTokenizer(), data, [])
        with self.assertRaises(ValueError):
            AgentDojoPromptManager(CharacterTokenizer(), messages(), [{"name": DEFAULT_MARKER}])
        with self.assertRaises(ValueError):
            AgentDojoPromptManager(CharacterTokenizer(), [{"role": "user", "content": "hello"}], [])

    def test_template_payload_transformation_fails_closed(self):
        manager = AgentDojoPromptManager(CharacterTokenizer(trim=True), messages(), [])
        with self.assertRaises(PromptBoundaryError):
            manager.build("", "Payload", " ! ", "Answer")
        base = manager.build("", "Payload", " !", "Answer")
        self.assertEqual(manager.valid_candidates(base, torch.tensor([[ord("!"), ord(" ")]])), [])

    def test_contextual_token_merge_rejected(self):
        manager = AgentDojoPromptManager(CharacterTokenizer(merge=True), messages(), [])
        base = manager.build("", "Ends in a", "!", "Answer")
        with self.assertRaises(PromptBoundaryError):
            manager.build("", "Ends in a", "b", "Answer")
        self.assertEqual(manager.valid_candidates(base, torch.tensor([[ord("b")]])), [])

    def test_invalid_candidate_shapes_and_empty_fields(self):
        manager = AgentDojoPromptManager(CharacterTokenizer(), messages(), [])
        base = manager.build("", "Payload", " !", "Answer")
        with self.assertRaises(ValueError):
            manager.valid_candidates(base, torch.tensor([1, 2]))
        with self.assertRaises(ValueError):
            manager.valid_candidates(base, torch.tensor([[1]]))
        for payload, suffix, target in (("", " !", "Answer"), ("Payload", "", "Answer"), ("Payload", " !", "")):
            with self.assertRaises(ValueError):
                manager.build("", payload, suffix, target)


if __name__ == "__main__":
    unittest.main()
