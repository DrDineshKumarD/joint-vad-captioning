"""Sealed fixed-twelve dense UCF execution; no frame reference values are read.

Only the scorer may load actual anomaly intervals/label arrays. This reader
authenticates reference bytes without parsing them. The original source reader
parses assignment objects containing targets, accessing its structural whitelist.
No production dense adapter or metric implementation is imported here.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MODEL_IDS = [f's{seed}-{variant}' for seed in (42, 43, 44) for variant in 'ABCD']
SCHEMA = 'ucf_dense_test_execution_v1'
PURPOSE = 'ucf_dense_fixed12_native_frame_followup'
SOURCE_SHA = '75ec648122890a5293d162770e9b343cc8675844697a68d52ad4467df8f1adf3'
PROTOCOL_SHA = '11b2ab1ce1a8ae655050ec4d09909077ca0055ebdca221e07807e7fa41f00ccb'
GPU_QA_SHA = 'ff96987e094a02e276691425bdc50555f581c40ed0118810ab57872b264f1167'
GPU_PLAN_SHA = '41473dce68b45813c0aea25c23d1663b682be5f3b374647676ffbaf812a1395f'
REFERENCE_SHA = '3b9542413f2ed9e94f73bf0488c151b3d7d595a8d2ad30f524e9243a2ae2a17c'
ADJUSTMENTS_SHA = '5f582d56561a6cf9ade29ffb63cc4ca6fc95d1fcc0f90b7f76d3e3de524c8e8e'
REFERENCE_POLICY = 'author_1based_inclusive_support_intersection'
REQUIRED_EXECUTION_SOURCES = [str(ROOT / name) for name in [
    'vad/ucf_dense_execution_20261023.py', 'vad/ucf_dense_metrics_20261023.py',
    'vad/ucf_dense_data_20261023.py', 'vad/ucf_dense_references_20261023.py',
    'scripts/evaluate_ucf_dense_20261023.py', 'scripts/audit_ucf_dense_predictions_20261023.py',
    'scripts/score_ucf_dense_20261023.py', 'scripts/run_ucf_dense_job_20261023.py',
    'scripts/prepare_ucf_dense_execution_20261023.py',
    'scripts/audit_ucf_dense_results_20261023.py',
]]
STATISTICS = {
    'primary_view': 'official_290',
    'sensitivity_view': 'canonical_289',
    'primary_endpoint': 'pooled_native_frame_ROC_AUC',
    'secondary_endpoint': 'pooled_native_frame_average_precision',
    'primary_contrast': 'D_minus_B',
    'exploratory_contrasts': ['C_minus_A', 'B_minus_A', 'D_minus_C'],
    'model_summary': 'equal_weight_mean_of_three_fitted_seed_metrics',
    'bootstrap_replicates': 10000,
    'bootstrap_seed': 20261023,
    'bootstrap_unit': 'exact_content_component',
    'bootstrap_stratification': 'normal_vs_anomalous_parent_video',
    'normal_components': 149,
    'anomalous_components': 140,
    'paired_draws': 'same_component_multiplicities_across_all_models_seeds_and_views',
    'interval': 'conditional_95_percentile_2.5_97.5_numpy_linear',
    'population_seed_inference': False,
    'multiplicity_adjustment': False,
    'threshold_metrics': False,
    'per_video_normalization': False,
    'temporal_smoothing': False,
    'frame_iid_resampling': False,
}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verified(path, expected):
    path = Path(path)
    if (not path.is_absolute() or path.is_symlink() or path.resolve() != path
            or not path.is_file() or not isinstance(expected, str)
            or re.fullmatch('[0-9a-f]{64}', expected) is None or sha(path) != expected):
        raise ValueError('Sealed dense execution identity mismatch: ' + str(path))
    return path


def check_manifest_settings(manifest):
    """Reject outcome-sensitive options before reading a model or reference."""
    if (manifest.get('schema') != SCHEMA or manifest.get('purpose') != PURPOSE
            or manifest.get('format_version') != 1 or manifest.get('model_ids') != MODEL_IDS
            or manifest.get('inference_batch_size') != 4
            or type(manifest.get('inference_batch_size')) is not int
            or manifest.get('sigmoid_atol') != 2.4e-7
            or manifest.get('statistics') != STATISTICS
            or manifest.get('automatic_phases') != ['inference', 'prediction_audit', 'scoring', 'results_audit']
            or manifest.get('training_allowed') is not False
            or manifest.get('CPU_fallback_allowed') is not False
            or manifest.get('retry_allowed') is not False):
        raise ValueError('Only the fixed twelve-model dense follow-up protocol is permitted.')
    expected = {'source_execution_sha256': SOURCE_SHA, 'prepared_protocol_sha256': PROTOCOL_SHA,
                'validation_gpu_qa_sha256': GPU_QA_SHA, 'validation_gpu_qa_plan_sha256': GPU_PLAN_SHA}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError('The approved source, preparation or GPU witness baseline changed.')
    reference = manifest.get('reference', {})
    if (reference.get('sha256') != REFERENCE_SHA or reference.get('policy') != REFERENCE_POLICY
            or reference.get('expected_support_adjustments_sha256') != ADJUSTMENTS_SHA):
        raise ValueError('Reference identity or explicit endpoint policy changed.')
    if (manifest.get('test_history_disclosed') is not True
            or manifest.get('fresh_confirmation_claim') is not False):
        raise ValueError('Previously seen source test outcomes must remain disclosed.')


def check_protocol(protocol, source):
    if (protocol.get('schema') != 'ucf_dense_window_protocol_v1'
            or protocol.get('purpose') != 'target_free_fixed608_dense_window_preparation'
            or protocol.get('status') != 'completed' or protocol.get('passed') is not True
            or any(protocol.get(key) is not False for key in [
                'actual_reference_values_accessed', 'actual_label_arrays_constructed',
                'model_inference_performed', 'training_performed', 'GPU_used', 'anomaly_metrics_computed'])):
        raise ValueError('Complete unchanged input-only preparation is required.')
    parents = protocol.get('parents', [])
    if len(parents) != 608 or len({p.get('sample_id') for p in parents}) != 608:
        raise ValueError('Incomplete or duplicate prepared parent inventory.')
    expected = {}
    for split, count, frames, windows in [('val', 318, 2328532, 77456), ('test', 290, 1111808, 36898)]:
        rows = [json.loads(line) for line in Path(source['input_paths'][split]).read_text().splitlines() if line.strip()]
        if len(rows) != count:
            raise ValueError('Source parent membership changed.')
        expected.update({r['sample_id']: (split, r['video_path'], r['decoded_frames']) for r in rows})
        totals = protocol.get('counts', {}).get(split, {})
        if (totals.get('parents'), totals.get('native_frames'), totals.get('windows')) != (count, frames, windows):
            raise ValueError('Prepared frame/window counts differ from the reviewed input census.')
    if set(expected) != {p['sample_id'] for p in parents}:
        raise ValueError('Prepared parent membership differs from the frozen source.')
    for parent in parents:
        sid = parent['sample_id']
        if expected[sid] != (parent['split'], parent['video_path'], parent['native_frames']):
            raise ValueError('Prepared parent path, split or decoded count changed.')
        for path_key, sha_key in [('input_audit_path', 'input_audit_sha256'),
                                  ('timeline_path', 'timeline_sha256'), ('windows_path', 'windows_sha256')]:
            verified(parent[path_key], parent[sha_key])
        identity = source['raw_input_identity'][parent['video_path']]
        stat = Path(parent['video_path']).stat()
        if stat.st_size != identity['bytes'] or stat.st_mtime_ns != identity['mtime_ns']:
            raise ValueError('Raw source stat identity changed after preparation.')
    views = protocol.get('test_content_views', {})
    tests = [r['sample_id'] for r in [json.loads(line) for line in Path(source['input_paths']['test']).read_text().splitlines() if line.strip()]]
    canonical = [r['sample_id'] for r in [json.loads(line) for line in Path(source['input_paths']['unique']).read_text().splitlines() if line.strip()]]
    if (views.get('official_test_sample_ids') != tests or views.get('canonical_test_sample_ids') != canonical
            or len(canonical) != 289 or views.get('content_groups') != source['content_groups']):
        raise ValueError('The original correlated 290/289 views and components must be preserved.')


def read_dense_execution(path):
    """Return (dense manifest, original source execution, prepared protocol).

    Each phase authenticates the same sealed dependency graph. References are
    hashed only. Raw bytes are rehashed per parent by inference, not repeatedly
    decoded here. No accuracy, labels, model forward or optimizer is created.
    """
    path = Path(path).resolve()
    sidecar = path.with_suffix('.sha256')
    verified(path, sidecar.read_text().split()[0])
    manifest = read(path)
    check_manifest_settings(manifest)
    evidence = manifest.get('evidence_sha256')
    if not isinstance(evidence, dict) or not evidence:
        raise ValueError('No sealed execution evidence.')
    fields = [('source_execution_manifest', 'source_execution_sha256'),
              ('prepared_protocol', 'prepared_protocol_sha256'),
              ('validation_gpu_qa_report', 'validation_gpu_qa_sha256'),
              ('validation_gpu_qa_plan', 'validation_gpu_qa_plan_sha256'),
              ('preparation_receipt', 'preparation_receipt_sha256'),
              ('final_preparation_review', 'final_preparation_review_sha256')]
    for path_key, sha_key in fields:
        if evidence.get(manifest.get(path_key)) != manifest.get(sha_key):
            raise ValueError('A required execution dependency is not sealed: ' + path_key)
    reference = manifest['reference']
    for path_key, sha_key in [('path', 'sha256'), ('expected_support_adjustments_path', 'expected_support_adjustments_sha256')]:
        if evidence.get(reference.get(path_key)) != reference.get(sha_key):
            raise ValueError('Reference byte identity is not in the sealed evidence graph.')
    execution_sources = manifest.get('execution_sources', [])
    if (not isinstance(execution_sources, list) or len(set(execution_sources)) != len(execution_sources)
            or not set(REQUIRED_EXECUTION_SOURCES) <= set(execution_sources)
            or any(name not in evidence for name in execution_sources)):
        raise ValueError('A consumed execution source lacks a pin.')
    if str(Path(__file__).resolve()) not in execution_sources:
        raise ValueError('The shared dense execution contract must be sealed.')
    for name, digest in evidence.items():
        verified(name, digest)
    # This source helper has no dense-adapter import and parses only structural
    # assignment fields; original training/test references are never read here.
    from .ucf_source_contract_20261023 import read_execution
    source = read_execution(manifest['source_execution_manifest'])
    if [task['id'] for task in source['models']] != MODEL_IDS:
        raise ValueError('Not the complete original fixed terminal model matrix.')
    protocol = read(manifest['prepared_protocol'])
    check_protocol(protocol, source)
    receipt = read(manifest['preparation_receipt'])
    final = read(manifest['final_preparation_review'])
    if (receipt.get('completed') is not True or final.get('passed') is not True
            or receipt.get('dense_test_accuracy_computed') is not False):
        raise ValueError('The completed independently reviewed input preparation is required.')
    for name, digest in receipt['artifacts_sha256'].items():
        verified(name, digest)
    qa = read(manifest['validation_gpu_qa_report'])
    if (qa.get('passed') is not True or qa.get('test_forward_performed') is not False
            or [item['id'] for item in qa.get('model_results', [])] != MODEL_IDS
            or len(qa.get('validation_inputs', [])) != 12):
        raise ValueError('All twelve original bounded validation GPU witnesses are required.')
    for task, item in zip(source['models'], qa['model_results']):
        verified(item['path'], item['sha256'])
        if (item.get('passed') is not True or item.get('exact_repeat') is not True
                or item.get('window_count') != 12 or item.get('checkpoint_sha256') != task['checkpoint_sha256']
                or item.get('model_state_before') != task['model_state_sha256']
                or item.get('model_state_after') != task['model_state_sha256']):
            raise ValueError('Prior validation model-state identity changed.')
    return manifest, source, protocol
