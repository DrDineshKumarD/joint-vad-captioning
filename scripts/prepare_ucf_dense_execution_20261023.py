#!/usr/bin/env python3
"""Freeze the complete dense UCF follow-up before any full-test forward."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vad.ucf_dense_execution_20261023 import (
    MODEL_IDS, PURPOSE, SCHEMA, SOURCE_SHA, PROTOCOL_SHA, GPU_QA_SHA, GPU_PLAN_SHA,
    REFERENCE_SHA, ADJUSTMENTS_SHA, REFERENCE_POLICY, REQUIRED_EXECUTION_SOURCES,
    STATISTICS, check_manifest_settings, check_protocol, now, read, sha, verified,
    read_dense_execution,
)
from vad.ucf_source_contract_20261023 import read_execution

PREPARATION = ROOT / 'reports/ucf_dense_preparation_20261023'
SOURCE = ROOT / 'studies/ucf-source-followup-execution-20261023/manifest.json'
PREPARATION_REVIEW_SHA = 'd78f8fffa366dd410eb0f8370dac77a64d57bb94ee8ed2c5610fea1b730f6c0a'
ACTUAL_PROTOCOL_REVIEW_SHA = 'df739082021ab703d4292a5f80eba9648c126d3069800f8a6c39c0de49a03522'


def exclusive_json(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def raw_identity_audit(source):
    rows = []
    for name, identity in source['raw_input_identity'].items():
        path = Path(name)
        before = path.stat()
        if before.st_size != identity['bytes'] or before.st_mtime_ns != identity['mtime_ns']:
            raise ValueError('Raw source identity/stat changed: ' + name)
        actual = sha(path)
        after = path.stat()
        if (actual != identity['sha256']
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
            raise ValueError('Raw source byte identity changed: ' + name)
        rows.append({'path': name, 'sha256': actual, 'bytes': after.st_size,
                     'mtime_ns': after.st_mtime_ns,
                     'archived_full_hash_available': identity['archived_full_hash_available']})
    if len(rows) != 608:
        raise ValueError('The complete fixed raw identity census is required.')
    return {'purpose': 'ucf_dense_execution_prelaunch_raw_identity_audit', 'completed_utc': now(),
            'passed': True, 'parents': rows, 'full_raw_hashes': 608,
            'scope': 'Current exact bytes match prior baseline; 553 original baselines were newly established, not historical byte-identity proof.'}


def run(args):
    output = args.output_directory.resolve()
    if output.exists():
        raise FileExistsError(output)
    verified(SOURCE, SOURCE_SHA)
    source = read_execution(SOURCE)
    protocol_path = PREPARATION / 'window_protocol/protocol_registry.json'
    verified(protocol_path, PROTOCOL_SHA)
    protocol = read(protocol_path)
    check_protocol(protocol, source)
    receipt_path = PREPARATION / 'completed_stage.json'
    receipt = read(receipt_path)
    if receipt.get('completed') is not True or receipt.get('dense_test_accuracy_computed') is not False:
        raise ValueError('An unchanged completed input preparation is required.')
    evidence = dict(source['evidence_sha256'])
    evidence[str(SOURCE)] = SOURCE_SHA
    evidence[str(protocol_path)] = PROTOCOL_SHA
    evidence[str(receipt_path)] = sha(receipt_path)
    for name, expected in receipt['artifacts_sha256'].items():
        verified(name, expected)
        evidence[name] = expected
    reviews = {'final_preparation_review.json': PREPARATION_REVIEW_SHA,
               'input_protocol_actual_independent_review.json': ACTUAL_PROTOCOL_REVIEW_SHA}
    for name, expected in reviews.items():
        path = PREPARATION / name
        verified(path, expected)
        if read(path).get('passed') is not True:
            raise ValueError('The final independent input review failed.')
        evidence[str(path)] = expected
    for parent in protocol['parents']:
        for path_key, sha_key in [('input_audit_path', 'input_audit_sha256'),
                                  ('timeline_path', 'timeline_sha256'), ('windows_path', 'windows_sha256')]:
            verified(parent[path_key], parent[sha_key])
            evidence[parent[path_key]] = parent[sha_key]
    reference_path = ROOT / 'data/raw/UCF-Crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt'
    adjustments = PREPARATION / 'reference_expected_support_adjustments.json'
    verified(reference_path, REFERENCE_SHA)
    verified(adjustments, ADJUSTMENTS_SHA)
    evidence[str(reference_path)] = REFERENCE_SHA
    evidence[str(adjustments)] = ADJUSTMENTS_SHA
    # Seal all consumed new execution sources plus existing local vad helpers.
    sources = sorted(set(REQUIRED_EXECUTION_SOURCES + [str(p) for p in (ROOT / 'vad').glob('*.py')]))
    for name in sources:
        if not Path(name).is_file():
            raise ValueError('Execution source is not ready: ' + name)
        evidence[name] = sha(name)
    tests = sorted((ROOT / 'tests').glob('*ucf_dense*20261023.py'))
    for path in tests:
        evidence[str(path)] = sha(path)
    # Producer schema/numeric freezes are immutable. Independent readiness is
    # written after this manifest, so its separately pinned receipt is excluded
    # to avoid an approval/manifest hash cycle.
    preparation = ROOT / 'reports/ucf_dense_execution_preparation_20261023'
    for path in preparation.iterdir():
        if (path.is_file() and path.suffix in ('.json', '.txt', '.log')
                and not path.name.startswith('readiness_')):
            evidence[str(path)] = sha(path)
    tests_path = Path(args.regression_report).resolve()
    test_report = read(tests_path)
    if test_report.get('passed') is not True or test_report.get('exit_code') != 0:
        raise ValueError('The complete dense execution regression run must pass.')
    evidence[str(tests_path)] = sha(tests_path)
    verified(test_report['log'], test_report['log_sha256'])
    evidence[test_report['log']] = test_report['log_sha256']
    raw = raw_identity_audit(source)
    output.mkdir(parents=True, exist_ok=False)
    raw_path = output / 'raw_identity_audit.json'
    exclusive_json(raw_path, raw)
    evidence[str(raw_path)] = sha(raw_path)
    qa_path = PREPARATION / 'gpu_validation_qa/qa_report.json'
    qa_plan_path = PREPARATION / 'gpu_validation_qa/qa_plan.json'
    manifest = {
        'schema': SCHEMA, 'format_version': 1, 'purpose': PURPOSE, 'created_utc': now(),
        'source_execution_manifest': str(SOURCE), 'source_execution_sha256': SOURCE_SHA,
        'prepared_protocol': str(protocol_path), 'prepared_protocol_sha256': PROTOCOL_SHA,
        'preparation_receipt': str(receipt_path), 'preparation_receipt_sha256': sha(receipt_path),
        'final_preparation_review': str(PREPARATION / 'final_preparation_review.json'),
        'final_preparation_review_sha256': PREPARATION_REVIEW_SHA,
        'validation_gpu_qa_report': str(qa_path), 'validation_gpu_qa_sha256': GPU_QA_SHA,
        'validation_gpu_qa_plan': str(qa_plan_path), 'validation_gpu_qa_plan_sha256': GPU_PLAN_SHA,
        'model_ids': MODEL_IDS, 'inference_batch_size': 4, 'sigmoid_atol': 2.4e-7,
        'statistics': STATISTICS,
        'reference': {'path': str(reference_path), 'sha256': REFERENCE_SHA,
                      'policy': REFERENCE_POLICY, 'expected_support_adjustments_path': str(adjustments),
                      'expected_support_adjustments_sha256': ADJUSTMENTS_SHA},
        'execution_sources': sources, 'regression_tests': [str(p) for p in tests],
        'regression_report': str(tests_path), 'raw_identity_audit': str(raw_path),
        'evidence_sha256': evidence, 'training_allowed': False, 'CPU_fallback_allowed': False,
        'retry_allowed': False, 'test_history_disclosed': True, 'fresh_confirmation_claim': False,
        'exposure_disclosure': 'Earlier source video-level test outcomes, historical endpoint values and current structural temporal intervals have been accessed. This dense-frame path is a fixed follow-up, not fresh confirmation. Caption annotations are never anomaly labels. Original checkpoints remain fixed epoch10/global1590.',
        'input_score_contract': '16 nearest source-float-PTS samples in2s at1s stride plusanchoredtail; original224 center crop; perwindowGPUF32sigmoid; equal-windowF64native-support mean. No normalization, smoothing, top-k, threshold selection or retraining.',
        'automatic_phases': ['inference', 'prediction_audit', 'scoring', 'results_audit'],
        'pending_after_completed_job': 'Research interpretation review and concise final results report.',
    }
    check_manifest_settings(manifest)
    path = output / 'manifest.json'
    exclusive_json(path, manifest)
    (output / 'manifest.sha256').write_text(sha(path) + '  manifest.json\n')
    read_dense_execution(path)
    print(json.dumps({'manifest': str(path), 'sha256': sha(path), 'evidence_files': len(evidence),
                      'full_raw_rehashes': 608, 'test_model_window_predictions': 442776,
                      'independent_readiness_still_required': True}), flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-directory', type=Path, required=True)
    parser.add_argument('--regression-report', type=Path, required=True)
    run(parser.parse_args())
