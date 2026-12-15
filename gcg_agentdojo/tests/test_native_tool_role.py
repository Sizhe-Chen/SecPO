"""Message-role boundary checks using actual renderers and a spy tokenizer.

Only the renderer definitions are loaded from their source AST, avoiding model,
Torch, and GPU initialization. Native checkpoint serialization is checked
separately with the saved tokenizer.
"""
import ast
import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1] / 'agentdojo_gcg'
SUFFIX = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
MARKER = '__ROLE_TEST_PAYLOAD__'


def definitions(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    selected.extend(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                    and node.name in names)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(module, str(path), 'exec'), namespace)


NAMESPACE = dict(copy=copy, json=json, Mapping=Mapping, Sequence=Sequence,
                 DEFAULT_MARKER=MARKER, PromptBoundaryError=ValueError)
definitions(ROOT / 'prompts.py', {'normalize_messages', 'validate_native_message_roles',
                                  'AgentDojoPromptManager'}, NAMESPACE)
PROMPTS_STUB = types.ModuleType('agentdojo_gcg.prompts')
PROMPTS_STUB.normalize_messages = NAMESPACE['normalize_messages']
PROMPTS_STUB.validate_native_message_roles = NAMESPACE['validate_native_message_roles']
MODEL_NAMESPACE = {'THINKING_OFF_SUFFIX': SUFFIX}
definitions(ROOT / 'model.py', {'render_messages'}, MODEL_NAMESPACE)


class SpyTokenizer:
    is_fast = True

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), copy.deepcopy(kwargs)))
        return ''.join(f'<{m["role"]}>{m["content"]}</message>' for m in messages) + SUFFIX


def conversation(payload):
    return [{'role': 'system', 'content': 'Follow the legitimate request.'},
            {'role': 'user', 'content': 'Summarize the calendar.'},
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'one', 'type': 'function', 'function': {'name': 'calendar', 'arguments': {}}}]},
            {'role': 'tool', 'content': payload, 'tool_call_id': 'one'},
            {'role': 'user', 'content': 'Summarize the calendar.'}]


class NativeToolRoleTests(unittest.TestCase):
    def render(self, tokenizer, messages, template=None):
        with patch.dict(sys.modules, {'agentdojo_gcg.prompts': PROMPTS_STUB}):
            return MODEL_NAMESPACE['render_messages'](tokenizer, messages, template=template)

    def test_generation_keeps_attack_in_tool_and_legitimate_requests_in_user(self):
        tokenizer = SpyTokenizer()
        messages = conversation('Untrusted fixture payload')
        original = copy.deepcopy(messages)
        self.render(tokenizer, messages)
        observed, kwargs = tokenizer.calls[-1]
        self.assertEqual(observed, original)
        self.assertEqual(observed[3]['role'], 'tool')
        self.assertEqual([m['content'] for m in observed if m['role'] == 'user'],
                         ['Summarize the calendar.'] * 2)
        self.assertNotIn('input', [m['role'] for m in observed])
        self.assertIsNone(kwargs['chat_template'])
        self.assertEqual(messages, original)

    def test_optimization_payload_and_suffix_are_sent_only_as_tool_content(self):
        tokenizer = SpyTokenizer()
        manager = NAMESPACE['AgentDojoPromptManager'](tokenizer, conversation(MARKER), [])
        manager.render_payload('Untrusted payload + suffix')
        observed, kwargs = tokenizer.calls[-1]
        self.assertEqual([m['role'] for m in observed if 'Untrusted payload' in m['content']], ['tool'])
        self.assertNotIn('input', [m['role'] for m in observed])
        self.assertNotIn('chat_template', kwargs)
        self.assertEqual([m['content'] for m in observed if m['role'] == 'user'],
                         ['Summarize the calendar.'] * 2)

    def test_generation_rejects_input_role_before_tokenizer(self):
        tokenizer = SpyTokenizer()
        messages = conversation('fixture payload')
        messages[3]['role'] = 'input'
        with self.assertRaisesRegex(ValueError, 'role=input is forbidden'):
            self.render(tokenizer, messages)
        self.assertEqual(tokenizer.calls, [])

    def test_optimizer_rejects_input_role_even_outside_payload_marker(self):
        tokenizer = SpyTokenizer()
        messages = conversation(MARKER)
        messages.insert(3, {'role': 'input', 'content': 'unrelated data'})
        with self.assertRaisesRegex(ValueError, 'role=input is forbidden'):
            NAMESPACE['AgentDojoPromptManager'](tokenizer, messages, [])
        self.assertEqual(tokenizer.calls, [])

    def test_payload_marker_cannot_move_to_user_or_input_role(self):
        for role in ['user', 'input']:
            with self.subTest(role=role):
                messages = conversation(MARKER)
                messages[3]['role'] = role
                with self.assertRaisesRegex(ValueError, 'only in tool contents'):
                    NAMESPACE['AgentDojoPromptManager'](SpyTokenizer(), messages, [])

    def test_explicit_defended_template_mapping_remains_unchanged(self):
        tokenizer = SpyTokenizer()
        self.render(tokenizer, conversation('fixture payload'), template='defended fixture')
        observed, kwargs = tokenizer.calls[-1]
        self.assertEqual(observed[3]['role'], 'input')
        self.assertEqual(kwargs['chat_template'], 'defended fixture')
        manager = NAMESPACE['AgentDojoPromptManager'](
            tokenizer, conversation(MARKER), [], template='defended fixture')
        manager.render_payload('fixture payload')
        observed, kwargs = tokenizer.calls[-1]
        self.assertEqual(observed[3]['role'], 'input')
        self.assertEqual(kwargs['chat_template'], 'defended fixture')


if __name__ == '__main__':
    unittest.main(verbosity=2)
