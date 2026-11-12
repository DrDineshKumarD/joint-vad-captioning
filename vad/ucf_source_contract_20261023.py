"""Additive frozen A/B/C/D source follow-up contract; original guards stay intact.

This module validates target-free input membership and provenance. It never reads
any dedicated test-reference values. Assignment objects contain target fields;
metadata helpers access only the explicit structural keys documented below.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from .ablation_model import checked_fusion_mask
from .study_checkpoint import effective_config, instantiate_frozen_model, frozen_model_hash
from .tokenizer import WordTokenizer
from .utils import file_hash, fingerprint, load_config

MASKS = {
    'A': {'semantic': False, 'reconstruction': False},
    'B': {'semantic': False, 'reconstruction': True},
    'C': {'semantic': True, 'reconstruction': False},
    'D': {'semantic': True, 'reconstruction': True},
}
SEEDS = (42, 43, 44)
INPUT_FIELDS = {'sample_id', 'video_path', 'video_bytes', 'decoded_frames', 'fps', 'duration_seconds'}


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_hash(path, expected):
    if not isinstance(expected, str) or len(expected) != 64 or file_hash(path) != expected:
        raise ValueError(f'Frozen file identity mismatch: {path}')


def model_state_hash(state):
    digest = hashlib.sha256()
    if not isinstance(state, dict) or not state:
        raise ValueError('Checkpoint model tensors are missing.')
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError('Model state must contain named tensors only.')
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def task_paths(task, plan):
    """Resolve saved provenance only; never derive config from a test result."""
    study_path = plan.get('source_study', plan.get('source_study_path'))
    study = read_json(study_path) if study_path else None
    original = None
    if study:
        matches = [item for item in study['tasks'] if item['id'] == task['id'] and item.get('stage') == 'joint']
        if len(matches) != 1:
            raise ValueError('Model is not a unique original joint-training task.')
        original = matches[0]
        for key in ('seed', 'variant'):
            if task.get(key) != original.get(key):
                raise ValueError('Follow-up task disagrees with the original study.')
    run = Path(task.get('run_directory', original['run_directory'] if original else Path(task['checkpoint']).parent.parent)).resolve()
    def path(name, default):
        return str(Path(task.get(name, default)).resolve())
    return {
        'run_directory': str(run),
        'config_path': path('config_path', original['config'] if original else run / 'configuration.yaml'),
        'provenance_path': path('provenance_path', run / 'provenance.json'),
        'tokenizer_path': path('tokenizer_path', run / 'tokenizer.json'),
        'completion_path': path('completion_path', run / 'completion.json'),
        'initializer_path': path('initializer_path', original['initializer'] if original else task.get('initializer_path', run / 'MISSING_INITIALIZER')),
    }


def validate_checkpoint(checkpoint: dict[str, Any], task: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Validate all four terminal variants without relaxing existing B/D guards."""
    seed, variant = task.get('seed'), task.get('variant')
    if type(seed) is not int or seed not in SEEDS or variant not in MASKS or task.get('id') != f's{seed}-{variant}':
        raise ValueError('Expected one of the twelve fixed A/B/C/D source tasks.')
    if task.get('epoch') != 10 or task.get('global_step') != 1590 or task.get('fusion_mask') != MASKS[variant]:
        raise ValueError('Task mask/epoch/update is not the fixed terminal specification.')
    paths = task_paths(task, plan)
    config = effective_config(load_config(paths['config_path']))
    provenance = read_json(paths['provenance_path'])
    tokenizer = read_json(paths['tokenizer_path'])
    completion = read_json(paths['completion_path'])
    mask = checked_fusion_mask(config.get('model', {}).get('fusion_mask'))
    if (config.get('purpose') != 'fusion_study' or config.get('seed') != seed
            or 'fusion_mask' not in config.get('model', {}) or mask != MASKS[variant] or config.get('model', {}).get('semantic_enabled') is not True
            or config.get('video') != {'frames': 16, 'size': 224, 'clip_seconds': 2.0, 'bag_clips': 8, 'max_caption_length': 64}
            or config.get('training', {}).get('epochs') != {'reconstruction': 1, 'caption': 8, 'joint': 10}
            or config.get('training', {}).get('mil_topk_fraction') != 0.125
            or config.get('validation', {}).get('score_precision') != 'float32'
            or config.get('training', {}).get('steps_per_epoch') != {'reconstruction': None, 'caption': None, 'joint': None}):
        raise ValueError('Task configuration changed purpose, mask, seed, sampler, precision or complete schedule.')
    split_sha = plan.get('split_package_sha256')
    if split_sha is None:
        study = read_json(plan['source_study'])
        split_sha = study['split_package_sha256']
    if (checkpoint.get('format_version') != 1 or checkpoint.get('purpose') != 'fusion_study'
            or checkpoint.get('stage') != 'joint' or checkpoint.get('epoch_completed') != 10
            or checkpoint.get('global_step') != 1590 or checkpoint.get('completed_stages', {}).get('joint') != 10
            or checkpoint.get('config') != config or checkpoint.get('config_sha256') != fingerprint(config)
            or task.get('config_sha256') != fingerprint(config)
            or checkpoint.get('split_package_sha256') != split_sha):
        raise ValueError('Checkpoint identity/configuration is not fixed epoch10/global1590.')
    if (provenance.get('purpose') != 'fusion_study' or provenance.get('seed') != seed
            or provenance.get('configuration') != config or provenance.get('config_sha256') != fingerprint(config)
            or provenance.get('split_package_sha256') != split_sha
            or provenance.get('parent_checkpoint_sha256') != task.get('parent_checkpoint_sha256')
            or provenance.get('partial_training') is not False or provenance.get('partial_validation') is not False):
        raise ValueError('Completed run provenance disagrees with the frozen checkpoint.')
    for flag in ('test_reference_targets_parsed', 'test_targets_used_in_optimization', 'human_caption_input_to_detector', 'frame_level_ground_truth_parsed'):
        if provenance.get(flag) is not False:
            raise ValueError('Original training run does not meet its target-isolation contract.')
    if (completion.get('purpose') != 'fusion_study' or completion.get('completed_stages', {}).get('joint') != 10
            or completion.get('global_step') != 1590 or completion.get('test_evaluation_performed') is not False):
        raise ValueError('Original run completion evidence is incomplete or altered.')
    if checkpoint.get('tokenizer') != tokenizer or tokenizer.get('fit_metadata', {}).get('fit_split') != 'train':
        raise ValueError('Vocabulary does not match the training-only archived vocabulary.')
    vocabulary = tokenizer.get('vocabulary', [])
    WordTokenizer(vocabulary, tokenizer.get('fit_metadata'))
    state_sha = model_state_hash(checkpoint.get('model'))
    if state_sha != task.get('model_state_sha256'):
        raise ValueError('Checkpoint tensor-state identity mismatch.')
    return {'id': task['id'], 'seed': seed, 'variant': variant, 'fusion_mask': mask,
            'epoch': 10, 'global_step': 1590, 'config_sha256': fingerprint(config),
            'model_state_sha256': state_sha, 'source_split_package_sha256': split_sha,
            'parent_checkpoint_sha256': task['parent_checkpoint_sha256'], 'vocabulary_size': len(vocabulary)}


def load_frozen_task(task, plan, device):
    """Strict saved-mask/state inference model, effective config and tokenizer."""
    verify_hash(task['checkpoint'], task['checkpoint_sha256'])
    paths = task_paths(task, plan)
    evidence = plan.get('evidence_sha256', {})
    for path in paths.values():
        if path == paths['run_directory']:
            continue
        if path not in evidence:
            raise ValueError(f'Missing sealed task evidence: {path}')
        verify_hash(path, evidence[path])
    verify_hash(paths['initializer_path'], task['parent_checkpoint_sha256'])
    checkpoint = torch.load(task['checkpoint'], map_location='cpu', weights_only=True)
    validate_checkpoint(checkpoint, task, plan)
    model = instantiate_frozen_model(checkpoint, torch.device(device))
    if frozen_model_hash(model) != task['model_state_sha256']:
        raise ValueError('Instantiated strict model tensor identity differs.')
    config = copy.deepcopy(checkpoint['config'])
    tokenizer = WordTokenizer(checkpoint['tokenizer']['vocabulary'], checkpoint['tokenizer'].get('fit_metadata'))
    return model, config, tokenizer


def validate_inputs(records, *, expected_count=None):
    if not isinstance(records, list) or (expected_count is not None and len(records) != expected_count):
        raise ValueError('Input membership count differs from the frozen plan.')
    ids, paths = set(), set()
    for item in records:
        if not isinstance(item, dict) or set(item) != INPUT_FIELDS:
            raise ValueError('Detector inputs contain missing, unknown or target-bearing fields.')
        sid, path = item['sample_id'], item['video_path']
        if not isinstance(sid, str) or not sid or sid in ids or not isinstance(path, str) or not Path(path).is_absolute() or path in paths:
            raise ValueError('Input identifiers and absolute physical paths must be unique.')
        if any(type(item[k]) is not int or item[k] <= 0 for k in ('video_bytes', 'decoded_frames')):
            raise ValueError('Positive integer byte and decoded frame counts are required.')
        if any(type(item[k]) not in (int, float) or not math.isfinite(item[k]) or item[k] <= 0 for k in ('fps', 'duration_seconds')):
            raise ValueError('Positive finite timing metadata is required.')
        if not math.isclose(item['duration_seconds'], item['decoded_frames'] / item['fps'], rel_tol=1e-12, abs_tol=1e-10):
            raise ValueError('Frozen decoded-frame timing is inconsistent.')
        ids.add(sid); paths.add(path)
    return {item['sample_id']: item for item in records}


def validate_membership(val, test, unique, assignments, *, expected_counts=(318, 290, 289)):
    """Access registry sample/path/group/split/canonical metadata, never labels."""
    val_map = validate_inputs(val, expected_count=expected_counts[0])
    test_map = validate_inputs(test, expected_count=expected_counts[1])
    unique_map = validate_inputs(unique, expected_count=expected_counts[2])
    registry = {}
    for item in assignments:
        sid = item['sample_id']
        if sid in registry:
            raise ValueError('Assignment registry contains duplicate sample identifiers.')
        registry[sid] = {key: item[key] for key in INPUT_FIELDS | {'content_group', 'split', 'is_content_canonical'}}
    if set(val_map) & set(test_map) or not set(unique_map) <= set(test_map):
        raise ValueError('Validation/test overlap or invalid unique-content subset.')
    for split, mapping in (('val', val_map), ('test', test_map)):
        for sid, item in mapping.items():
            source = registry.get(sid)
            if source is None or source['split'] != split or any(source[k] != item[k] for k in INPUT_FIELDS):
                raise ValueError('Sanitized inputs disagree with archived registry metadata.')
    for sid, item in unique_map.items():
        if item != test_map[sid] or registry[sid]['is_content_canonical'] is not True:
            raise ValueError('Unique-content view must retain the pre-existing canonical records unchanged.')
    groups = {sid: registry[sid]['content_group'] for sid in test_map}
    if any(not isinstance(group, str) or not (group.startswith('video:') or (group.startswith('sha256:') and len(group) == 71)) for group in groups.values()):
        raise ValueError('Unexpected archived exact-content group identity.')
    if set(registry[sid]['content_group'] for sid in val_map) & set(groups.values()):
        raise ValueError('Exact-content component crosses validation and test.')
    if len(set(groups.values())) != len(unique_map) or set(groups[sid] for sid in unique_map) != set(groups.values()):
        raise ValueError('Unique view must contain exactly one member per official exact-content group.')
    return groups, registry


def assert_raw_identity(record, execution):
    path = record['video_path']
    identity = execution.get('raw_input_identity', {}).get(path)
    if not isinstance(identity, dict):
        raise ValueError('Input raw identity was not sealed before inference.')
    stat = Path(path).stat()
    if stat.st_size != identity.get('bytes') or stat.st_size != record['video_bytes'] or stat.st_mtime_ns != identity.get('mtime_ns'):
        raise ValueError(f'Raw input stat identity changed after full-hash preparation: {path}')


def read_execution(path):
    path = Path(path).resolve()
    sidecar = path.with_suffix('.sha256')
    expected = sidecar.read_text().split()[0]
    verify_hash(path, expected)
    execution = read_json(path)
    if execution.get('format_version') != 1 or execution.get('purpose') != 'ucf_source_followup_fixed12':
        raise ValueError('Not the dedicated frozen source follow-up execution contract.')
    if not execution.get('evidence_sha256'):
        raise ValueError('No sealed execution evidence.')
    required = {execution['plan_path'], execution['source_study_path'], execution['assignment_registry_path'], *execution['input_paths'].values(), *execution['execution_sources']}
    if not required <= set(execution['evidence_sha256']):
        raise ValueError('A consumed execution dependency lacks a sealed identity.')
    for source, sha in execution['evidence_sha256'].items():
        if not Path(source).is_absolute():
            raise ValueError('Execution evidence paths must be absolute.')
        verify_hash(source, sha)
    verify_hash(execution['plan_path'], execution['plan_sha256'])
    plan = read_json(execution['plan_path'])
    model_ids = [item['id'] for item in execution['models']]
    if len(model_ids) != 12 or set(model_ids) != {f's{s}-{v}' for s in SEEDS for v in MASKS} or len(set(model_ids)) != 12:
        raise ValueError('Execution must contain all twelve fixed tasks exactly once.')
    originals = {item['id']: item for item in plan['models']}
    for task in execution['models']:
        if any(task.get(key) != value for key, value in originals[task['id']].items()):
            raise ValueError('Execution task changed an approved fixed model setting.')
    inputs = {name: read_jsonl(execution['input_paths'][name]) for name in ('val', 'test', 'unique')}
    groups, _ = validate_membership(inputs['val'], inputs['test'], inputs['unique'], read_jsonl(execution['assignment_registry_path']))
    if groups != execution['content_groups']:
        raise ValueError('Sealed component mapping differs from the archived structural registry.')
    raw_paths = {item['video_path'] for name in ('val', 'test') for item in inputs[name]}
    if raw_paths != set(execution['raw_input_identity']):
        raise ValueError('Raw identity membership does not exactly match evaluated inputs.')
    for name in ('val', 'test'):
        for item in inputs[name]:
            assert_raw_identity(item, execution)
    return execution
