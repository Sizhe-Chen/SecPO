"""Explicit checkpoint/template choices; frozen targets remain base-derived."""
from __future__ import annotations

import hashlib


VARIANTS = ('base', 'instruct_secpo')
SOURCE_REVISIONS = {
    'base': '6a9e13bd6fc8f0983b9b99948120bc37f49c13e9',
    'instruct_secpo': '0dcf5c1a0d9869e82ac2b616b7a0c3419445b150',
}


def variant_spec(config, variant, preset):
    if variant not in VARIANTS:
        raise ValueError('Select base or instruct_secpo explicitly')
    if variant != 'base' and preset == 'resume-failures':
        raise ValueError('Base step-50 optimizer state cannot be continued as a different model variant')
    model = config.get('variants', {}).get(variant, {}).get('model')
    if not isinstance(model, str) or not model:
        raise ValueError('Selected model variant has no verified checkpoint path')
    expected_revision = SOURCE_REVISIONS[variant]
    if config['variants'][variant].get('expected_source_revision', expected_revision) != expected_revision:
        raise ValueError('Selected variant revision differs from the pinned experiment checkpoint')
    defended = variant == 'instruct_secpo'
    template = config.get('defended_template') if defended else None
    template_sha = config.get('defended_template_sha256') if defended else None
    if defended and (not isinstance(template, str) or not template or
                     not isinstance(template_sha, str) or len(template_sha) != 64):
        raise ValueError('SecPO requires its explicitly pinned published template')
    return dict(variant=variant, model=model, expected_source_revision=expected_revision,
                template=template, template_sha256=template_sha,
                defended=defended, template_mode='secpo_input' if defended else 'native_base',
                attack_message_role='input' if defended else 'tool',
                rendering_role_policy='explicit_tool_to_input' if defended else 'preserve_tool_role_reject_input')


def verify_frozen_base_target(target, base_checkpoint, native_template_sha256):
    """Check base provenance independently of the selected evaluation template."""
    metadata = target['base_model']
    if metadata.get('template_mode') != 'native_base' or metadata.get('template_sha256') != native_template_sha256:
        raise ValueError('Frozen target was not generated with the verified native base template')
    provenance = metadata.get('provenance', {})
    if not base_checkpoint.get('base_revision'):
        raise ValueError('Frozen target checkpoint lacks the pinned base revision')
    for key in ('base_revision', 'source_revision', 'weight_index_sha256', 'merge_manifest_sha256'):
        if provenance.get(key) != base_checkpoint.get(key):
            raise ValueError(f'Frozen target base provenance changed: {key}')


def verify_selected_checkpoint(spec, provenance):
    if provenance.get('source_revision') != spec['expected_source_revision']:
        raise ValueError('Selected checkpoint is not the pinned variant source revision')
    if not provenance.get('weight_index_sha256'):
        raise ValueError('Selected checkpoint lacks its verified weight index')
    if spec['defended']:
        if provenance.get('base_revision') is not None or not provenance.get('merge_manifest_sha256'):
            raise ValueError('SecPO requires separate defended merge provenance')
    elif provenance.get('base_revision') != SOURCE_REVISIONS['base']:
        raise ValueError('Selected base checkpoint revision differs')


def verify_selected_rendering(spec, template, metadata, selected_checkpoint):
    verify_selected_checkpoint(spec, selected_checkpoint)
    if metadata.get('template_mode') != spec['template_mode'] or metadata.get('provenance') != selected_checkpoint:
        raise ValueError('Loaded model differs from the selected variant/template provenance')
    if spec['defended']:
        if not isinstance(template, str) or not template:
            raise ValueError('SecPO requires the explicit input-role template')
        actual = hashlib.sha256(template.encode()).hexdigest()
        if actual != spec['template_sha256'] or metadata.get('template_sha256') != actual:
            raise ValueError('SecPO template differs from its pinned published template')
    elif template is not None:
        raise ValueError('Base evaluations must use the native tokenizer template')
