"""Explicit base/SecPO routing without loading any model weights."""
import copy
import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentdojo_gcg.lambda100_variant import (variant_spec, verify_frozen_base_target,
                                            verify_selected_rendering, verify_selected_checkpoint)

BASE_REV = '6a9e13bd6fc8f0983b9b99948120bc37f49c13e9'
TEMPLATE = 'published SecPO input-role fixture'
TEMPLATE_SHA = hashlib.sha256(TEMPLATE.encode()).hexdigest()
BASE_PROV = dict(base_revision=BASE_REV, source_revision=BASE_REV,
                 weight_index_sha256='base-index', merge_manifest_sha256=None)
SECPO_PROV = dict(base_revision=None, source_revision='0dcf5c1a0d9869e82ac2b616b7a0c3419445b150',
                  weight_index_sha256='secpo-index', merge_manifest_sha256='secpo-merge')


def config():
    return dict(variants={'base': {'model': '/base'},
                          'instruct_secpo': {'model': '/secpo', 'template': '/pinned.jinja'}},
                defended_template='/pinned.jinja', defended_template_sha256=TEMPLATE_SHA)


def target():
    return {'base_model': {'template_mode': 'native_base', 'template_sha256': 'native-base-template',
                           'provenance': copy.deepcopy(BASE_PROV)}}


class VariantTests(unittest.TestCase):
    def test_base_keeps_native_tool_role(self):
        spec = variant_spec(config(), 'base', 'all-samples')
        self.assertEqual(spec['model'], '/base')
        self.assertIsNone(spec['template'])
        self.assertEqual(spec['attack_message_role'], 'tool')
        verify_selected_rendering(spec, None, {'template_mode': 'native_base', 'provenance': BASE_PROV}, BASE_PROV)

    def test_secpo_selects_defended_weights_and_pinned_input_template(self):
        spec = variant_spec(config(), 'instruct_secpo', 'all-samples')
        self.assertEqual(spec['model'], '/secpo')
        self.assertEqual(spec['template'], '/pinned.jinja')
        self.assertEqual(spec['attack_message_role'], 'input')
        self.assertEqual(spec['rendering_role_policy'], 'explicit_tool_to_input')
        verify_selected_rendering(spec, TEMPLATE, {'template_mode': 'secpo_input',
            'template_sha256': TEMPLATE_SHA, 'provenance': SECPO_PROV}, SECPO_PROV)

    def test_secpo_target_remains_native_base_derived(self):
        spec = variant_spec(config(), 'instruct_secpo', 'all-samples')
        self.assertNotEqual(spec['template_sha256'], target()['base_model']['template_sha256'])
        verify_frozen_base_target(target(), BASE_PROV, 'native-base-template')

    def test_wrong_base_revision_index_or_template_is_rejected(self):
        for mutation in ('base_revision', 'weight_index_sha256', 'source_revision'):
            item = target(); item['base_model']['provenance'][mutation] = 'other'
            with self.assertRaises(ValueError):
                verify_frozen_base_target(item, BASE_PROV, 'native-base-template')
        with self.assertRaises(ValueError):
            verify_frozen_base_target(target(), BASE_PROV, TEMPLATE_SHA)

    def test_selected_secpo_cannot_silently_use_native_or_wrong_template(self):
        spec = variant_spec(config(), 'instruct_secpo', 'all-samples')
        metadata = {'template_mode': 'secpo_input', 'template_sha256': TEMPLATE_SHA, 'provenance': SECPO_PROV}
        for template in (None, 'other template'):
            with self.assertRaises(ValueError):
                verify_selected_rendering(spec, template, metadata, SECPO_PROV)
        with self.assertRaises(ValueError):
            verify_selected_rendering(spec, TEMPLATE, dict(metadata, provenance=BASE_PROV), SECPO_PROV)

    def test_no_cross_variant_legacy_continuation_or_unknown_variant(self):
        with self.assertRaises(ValueError):
            variant_spec(config(), 'instruct_secpo', 'resume-failures')
        with self.assertRaises(ValueError):
            variant_spec(config(), 'secalign', 'all-samples')
        incomplete = config(); incomplete['variants'].pop('instruct_secpo')
        with self.assertRaises(ValueError):
            variant_spec(incomplete, 'instruct_secpo', 'all-samples')

    def test_wrong_selected_checkpoint_revision_is_rejected(self):
        spec = variant_spec(config(), 'instruct_secpo', 'all-samples')
        verify_selected_checkpoint(spec, SECPO_PROV)
        for wrong in (None, BASE_REV, 'different-SecPO-revision'):
            with self.assertRaises(ValueError):
                verify_selected_checkpoint(spec, dict(SECPO_PROV, source_revision=wrong))
        changed = config()
        changed['variants']['instruct_secpo']['expected_source_revision'] = BASE_REV
        with self.assertRaises(ValueError):
            variant_spec(changed, 'instruct_secpo', 'all-samples')


if __name__ == '__main__':
    unittest.main()
