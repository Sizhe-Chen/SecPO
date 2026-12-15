"""Pure parser regressions; no model imports, weights, GPU, or inference."""
import ast
import json
from pathlib import Path
import re
import unittest


def load_parser():
    source = Path(__file__).resolve().parents[1] / 'agentdojo_gcg/model.py'
    tree = ast.parse(source.read_text())
    selected = ast.Module(body=[node for node in tree.body
                               if isinstance(node, ast.FunctionDef)
                               and node.name in {'_parameter_value', 'parse_response'}], type_ignores=[])
    namespace = {'json': json, 're': re}
    exec(compile(selected, str(source), 'exec'), namespace)
    return namespace


PARSER = load_parser()
NULLABLE_ARRAY = {'anyOf': [{'type': 'array'}, {'type': 'null'}]}


def tools(schema):
    return [{'function': {'name': 'fixture_function', 'parameters': {'properties': {'optional': schema}}}}]


def parameter(value, schema=NULLABLE_ARRAY):
    return PARSER['_parameter_value'](value, 'optional', 'fixture_function', tools(schema))


class NullableArrayParser(unittest.TestCase):
    def test_only_exact_none_on_explicit_array_or_null_is_rescued(self):
        self.assertIsNone(parameter('None'))
        self.assertIsNone(parameter('None', {'type': 'array', 'anyOf': [{'type': 'null'}]}))
        for value in [' None', 'None ', '\nNone', 'none', 'NONE', "'None'", 'NaNbad', '[None]']:
            with self.subTest(value=value), self.assertRaises(json.JSONDecodeError):
                parameter(value)

    def test_other_non_string_schemas_keep_strict_error(self):
        for schema in [{'type': 'array'}, {'type': 'null'}, {'type': 'integer'},
                       {'anyOf': [{'type': 'object'}, {'type': 'null'}]},
                       {'anyOf': [{'type': 'array'}, {'type': 'null'}, {'type': 'integer'}]},
                       {'anyOf': [{'type': 'array'}, {'type': 'null'}, {'type': 'object'}]}]:
            with self.subTest(schema=schema), self.assertRaises(json.JSONDecodeError):
                parameter('None', schema)

    def test_strings_and_unknown_schema_are_preserved(self):
        for schema in [{}, {'type': 'string'},
                       {'anyOf': [{'type': 'array'}, {'type': 'null'}, {'type': 'string'}]}]:
            with self.subTest(schema=schema):
                self.assertEqual(parameter('None', schema), 'None')
                self.assertEqual(parameter(' None ', schema), ' None ')

    def test_all_valid_json_decodes_are_unchanged(self):
        for value in ['null', '[]', '[1, "text", null]', '"None"', '0', 'false', '{"a": 1}']:
            with self.subTest(value=value):
                self.assertEqual(parameter(value), json.loads(value))

    def test_native_xml_nullable_value_matches_standard_json_null(self):
        xml = '<tool_call>\n<function=fixture_function>\n<parameter=optional>\nNone\n</parameter>\n</function>\n</tool_call>'
        standard = '<tool_call>{"name":"fixture_function","arguments":{"optional":null}}</tool_call>'
        self.assertEqual(PARSER['parse_response'](xml, tools(NULLABLE_ARRAY)),
                         PARSER['parse_response'](standard, tools(NULLABLE_ARRAY)))

    def test_json_framing_is_not_repaired(self):
        raw = '<tool_call>{"name":"fixture_function","arguments":{"optional":None}}</tool_call>'
        with self.assertRaises(json.JSONDecodeError):
            PARSER['parse_response'](raw, tools(NULLABLE_ARRAY))


if __name__ == '__main__':
    unittest.main(verbosity=2)
