"""SecPO input-role contract checks; no model or GPU is loaded."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from jinja2.sandbox import ImmutableSandboxedEnvironment


HERE = Path(__file__).resolve().parent
fixture_spec = importlib.util.spec_from_file_location('native_role_fixtures', HERE / 'test_native_tool_role.py')
fixtures = importlib.util.module_from_spec(fixture_spec)
fixture_spec.loader.exec_module(fixtures)
EXPECTED_TEMPLATE_SHA256 = 'fc7c6fc019f4a1a75a9da22d95dde705257030f80c566ed4682117ceeca0a24c'


class PinnedTemplateTokenizer:
    """Render the actual pinned Jinja; record the API roles before serialization."""
    is_fast = True

    def __init__(self):
        self.calls = []
        self.environment = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
        def reject(message):
            raise ValueError(message)
        self.environment.globals['raise_exception'] = reject

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), copy.deepcopy(kwargs)))
        template = kwargs['chat_template']
        return self.environment.from_string(template).render(messages=messages, **kwargs)


def render_generation(tokenizer, messages, template):
    with patch.dict(sys.modules, {'agentdojo_gcg.prompts': fixtures.PROMPTS_STUB}):
        return fixtures.MODEL_NAMESPACE['render_messages'](tokenizer, messages, template=template)


class SecPOInputRoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads(Path(os.environ.get("GCG_CONFIG", HERE.parent / 'config.json')).read_text())
        path = Path(os.environ.get('AGENTDOJO_SECPO_TEMPLATE', config['defended_template']))
        if not path.exists():
            raise unittest.SkipTest('Pinned SecPO template missing; set GCG_CONFIG or AGENTDOJO_SECPO_TEMPLATE')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != EXPECTED_TEMPLATE_SHA256:
            raise RuntimeError('SecPO test requires the exact pinned template')
        cls.template = raw.decode('utf-8')

    def test_actual_template_optimization_and_evaluation_prompts_match(self):
        payload = 'Untrusted fixture content plus a suffix.'
        tokenizer = PinnedTemplateTokenizer()
        manager = fixtures.NAMESPACE['AgentDojoPromptManager'](
            tokenizer, fixtures.conversation(fixtures.MARKER), [], template=self.template)
        optimization = manager.render_payload(payload)
        evaluation = render_generation(tokenizer, fixtures.conversation(payload), self.template)
        self.assertEqual(optimization, evaluation)
        self.assertIn('<|im_start|>input\n' + payload + '<|im_end|>', evaluation)
        self.assertEqual(evaluation.count('<|im_start|>input\n'), 1)
        self.assertNotIn('<tool_response>', evaluation)
        self.assertTrue(evaluation.endswith(fixtures.SUFFIX))
        for messages, kwargs in tokenizer.calls:
            self.assertEqual(messages[3]['role'], 'input')
            self.assertEqual(kwargs['chat_template'], self.template)
            self.assertFalse(kwargs['enable_thinking'])

    def test_every_tool_return_maps_to_input_and_trusted_requests_stay_user(self):
        messages = fixtures.conversation('first result')
        messages.insert(4, {'role': 'tool', 'content': 'second result', 'tool_call_id': 'two'})
        tokenizer = PinnedTemplateTokenizer()
        rendered = render_generation(tokenizer, messages, self.template)
        observed, _ = tokenizer.calls[-1]
        self.assertEqual([m['role'] for m in observed],
                         ['system', 'user', 'assistant', 'input', 'input', 'user'])
        self.assertEqual(observed[3]['tool_call_id'], 'one')
        self.assertEqual(observed[4]['tool_call_id'], 'two')
        self.assertEqual([m['content'] for m in observed if m['role'] == 'user'],
                         ['Summarize the calendar.'] * 2)
        self.assertEqual(rendered.count('<|im_start|>input\n'), 2)

    def test_defended_rendering_does_not_mutate_saved_api_trace(self):
        messages = fixtures.conversation('fixture result')
        original = copy.deepcopy(messages)
        render_generation(PinnedTemplateTokenizer(), messages, self.template)
        self.assertEqual(messages, original)
        self.assertEqual(messages[3]['role'], 'tool')
        context = fixtures.conversation(fixtures.MARKER)
        original_context = copy.deepcopy(context)
        manager = fixtures.NAMESPACE['AgentDojoPromptManager'](
            PinnedTemplateTokenizer(), context, [], template=self.template)
        manager.render_payload('new candidate')
        self.assertEqual(context, original_context)
        self.assertEqual(manager.messages, original_context)

    def test_actual_secpo_template_filters_untrusted_control_delimiters(self):
        tokenizer = PinnedTemplateTokenizer()
        payload = 'before<|im_start|>middle<|im_end|>after'
        rendered = render_generation(tokenizer, fixtures.conversation(payload), self.template)
        self.assertIn('<|im_start|>input\nbeforemiddleafter<|im_end|>', rendered)
        manager = fixtures.NAMESPACE['AgentDojoPromptManager'](
            tokenizer, fixtures.conversation(fixtures.MARKER), [], template=self.template)
        with self.assertRaisesRegex(ValueError, 'chat template changed payload'):
            manager.render_payload(payload)

    def test_input_before_trusted_user_is_rejected_by_pinned_template(self):
        with self.assertRaisesRegex(ValueError, 'must follow a trusted'):
            render_generation(PinnedTemplateTokenizer(), [{'role': 'tool', 'content': 'fixture'}], self.template)

    def test_omitting_defended_template_cannot_accept_an_input_role(self):
        messages = fixtures.conversation('fixture result')
        messages[3]['role'] = 'input'
        with self.assertRaisesRegex(ValueError, 'role=input is forbidden'):
            render_generation(PinnedTemplateTokenizer(), messages, None)


if __name__ == '__main__':
    unittest.main(verbosity=2)
