#!/usr/bin/env python3
"""Independent target-free replay of every fixed source dense prediction.

No production temporal adapter or score aggregator is imported. All detector
outputs must already be sealed before this auditor begins; anomaly references
are neither parsed nor used. CPU sigmoid checks use the prefrozen tolerance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCHEMA = 'ucf_dense_prediction_audit_v1'
PURPOSE = 'independent_ucf_dense_complete_prediction_replay'
MODEL_IDS = [f's{s}-{v}' for s in (42, 43, 44) for v in 'ABCD']
SIGMOID_ATOL = 2.4e-7
FREEZE_SHA = '4cd1a0b0bdcb1e3a6c3283861f1e0f3818ea37437ec64aaa6d06ca5405a78cc4'
PREPARED_FIELDS = {
    'native_time_num', 'native_time_den', 'window_start_num', 'window_start_den',
    'window_end_num', 'window_end_den', 'origin_num', 'origin_den',
    'support_end_num', 'support_end_den', 'final_duration_num', 'final_duration_den',
    'native_ordinal0', 'native_pts', 'native_time_base_num', 'native_time_base_den',
    'native_source_float_time', 'native_support_votes', 'window_index',
    'native_support_start0', 'native_support_stop0', 'selected_ordinals0',
    'requested_times', 'sampled_times', 'repeated', 'outside_interval',
}
PAYLOAD_FIELDS = {'fused_logits', 'visual_logits', 'reconstruction_error', 'probabilities',
                  'native_frame_scores', 'native_votes'}


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name):
    require(isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)),
            name + ' must be an integer without coercion.')
    return int(value)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify_file(path, expected):
    path = Path(path)
    require(path.is_absolute() and path.is_file() and not path.is_symlink()
            and path.resolve() == path, 'Require an absolute unaliased evidence file.')
    require(isinstance(expected, str) and len(expected) == 64 and file_hash(path) == expected,
            'Changed byte identity: ' + str(path))
    return path


def load_npz(path, expected):
    verify_file(path, expected)
    with np.load(path, allow_pickle=False) as archive:
        require(len(archive.files) == len(set(archive.files)), 'Duplicate prediction/archive array keys.')
        return {key: archive[key] for key in archive.files}


def exact_fractions(arrays, prefix, length):
    numerator, denominator = arrays[prefix + '_num'], arrays[prefix + '_den']
    require(numerator.dtype == np.int64 and denominator.dtype == np.int64
            and numerator.shape == denominator.shape == (length,)
            and np.all(denominator > 0), 'Invalid exact fractions: ' + prefix)
    return tuple(Fraction(int(n), int(d)) for n, d in zip(numerator, denominator))


def equal_f64_bits(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    return (actual.dtype == np.float64 and actual.shape == expected.shape
            and np.array_equal(actual.view(np.uint64), expected.view(np.uint64)))


def verify_prepared(arrays, native_count, window_count):
    """Reconstruct frozen exact support and source-float samples independently."""
    n, w = integer(native_count, 'Native count'), integer(window_count, 'Window count')
    require(n > 0 and w > 0 and set(arrays) == PREPARED_FIELDS, 'Prepared schema/count mismatch.')
    vectors = {'native_ordinal0': (np.int64, n), 'native_pts': (np.int64, n),
        'native_time_base_num': (np.int64, n), 'native_time_base_den': (np.int64, n),
        'native_source_float_time': (np.float64, n), 'native_support_votes': (np.int32, n),
        'window_index': (np.int64, w), 'native_support_start0': (np.int64, w),
        'native_support_stop0': (np.int64, w)}
    for name, (dtype, length) in vectors.items():
        require(arrays[name].dtype == dtype and arrays[name].shape == (length,),
                'Prepared vector dtype/shape mismatch: ' + name)
    for name, dtype in (('selected_ordinals0', np.int64), ('requested_times', np.float64),
                        ('sampled_times', np.float64), ('repeated', np.bool_),
                        ('outside_interval', np.bool_)):
        require(arrays[name].dtype == dtype and arrays[name].shape == (w, 16),
                'Prepared sample dtype/shape mismatch: ' + name)
    require(np.array_equal(arrays['native_ordinal0'], np.arange(n, dtype=np.int64))
            and np.array_equal(arrays['window_index'], np.arange(w, dtype=np.int64)),
            'Prepared native/window order changed.')
    require(np.all(arrays['native_time_base_num'] > 0) and np.all(arrays['native_time_base_den'] > 0),
            'Nonpositive native time base.')
    times = exact_fractions(arrays, 'native_time', n)
    origin, = exact_fractions(arrays, 'origin', 1)
    support_end, = exact_fractions(arrays, 'support_end', 1)
    final_duration, = exact_fractions(arrays, 'final_duration', 1)
    absolute = tuple(int(p) * Fraction(int(a), int(b)) for p, a, b in zip(
        arrays['native_pts'], arrays['native_time_base_num'], arrays['native_time_base_den']))
    require(tuple(t - origin for t in absolute) == times and times[0] == 0
            and all(b > a for a, b in zip(times, times[1:])), 'Native PTS/support clocks changed.')
    require(final_duration > 0 and support_end == times[-1] + final_duration,
            'Final native display support changed.')
    source_times = np.asarray([float(t) - float(origin) for t in absolute], np.float64)
    require(np.all(np.isfinite(source_times)) and np.all(np.diff(source_times) > 0)
            and equal_f64_bits(arrays['native_source_float_time'], source_times),
            'Source floating timestamp mapping changed.')
    width = min(Fraction(2), support_end)
    tail = support_end - width
    starts = [Fraction(i) for i in range(tail.numerator // tail.denominator + 1)]
    if starts[-1] != tail:
        starts.append(tail)
    ends = [start + width for start in starts]
    require(len(starts) == w and exact_fractions(arrays, 'window_start', w) == tuple(starts)
            and exact_fractions(arrays, 'window_end', w) == tuple(ends),
            'Frozen two-second/one-second/tail window plan changed.')
    left_pointer = right_pointer = 0
    difference = np.zeros(n + 1, np.int64)
    lefts, rights = [], []
    for index, (start, end) in enumerate(zip(starts, ends)):
        while left_pointer < n and times[left_pointer] < start:
            left_pointer += 1
        while right_pointer < n and times[right_pointer] < end:
            right_pointer += 1
        require(left_pointer < right_pointer, 'An expected window has no native support.')
        lefts.append(left_pointer)
        rights.append(right_pointer)
        difference[left_pointer] += 1
        difference[right_pointer] -= 1
        start_f, end_f = float(start), float(end)
        targets = np.asarray([start_f + j * ((end_f - start_f) / 16) for j in range(16)], np.float64)
        selected = []
        for target in targets:
            insertion = int(np.searchsorted(source_times, target, side='left'))
            choices = [i for i in (insertion - 1, insertion) if 0 <= i < n]
            selected.append(min(choices, key=lambda i: (abs(float(source_times[i]) - float(target)),
                                                       float(source_times[i]))))
        sampled = source_times[selected]
        seen = set()
        repeated = []
        for native_index in selected:
            repeated.append(native_index in seen)
            seen.add(native_index)
        outside = [t < start_f - 1e-6 or t >= end_f + 1e-6 for t in sampled]
        require(np.array_equal(arrays['selected_ordinals0'][index], selected)
                and equal_f64_bits(arrays['requested_times'][index], targets)
                and equal_f64_bits(arrays['sampled_times'][index], sampled)
                and np.array_equal(arrays['repeated'][index], repeated)
                and np.array_equal(arrays['outside_interval'][index], outside),
                'Frozen source nearest-PTS sample/tie/mask plan changed.')
    votes64 = np.cumsum(difference[:-1])
    require(np.all(votes64 > 0) and np.all(votes64 <= np.iinfo(np.int32).max),
            'Incomplete or overflowing all-frame support.')
    votes = votes64.astype(np.int32)
    require(np.array_equal(arrays['native_support_start0'], lefts)
            and np.array_equal(arrays['native_support_stop0'], rights)
            and np.array_equal(arrays['native_support_votes'], votes),
            'Frozen native support boundaries/votes changed.')
    return {'native_count': n, 'window_count': w, 'lefts': tuple(lefts),
            'rights': tuple(rights), 'votes': votes}


def verify_payload(arrays, prepared):
    """Replay archived F32 probabilities into bit-exact F64 native scores."""
    n, w = prepared['native_count'], prepared['window_count']
    require(set(arrays) == PAYLOAD_FIELDS, 'Prediction archive schema differs.')
    for name in ('fused_logits', 'visual_logits', 'reconstruction_error', 'probabilities'):
        value = arrays[name]
        require(value.dtype == np.float32 and value.shape == (w,) and np.all(np.isfinite(value)),
                'Raw prediction dtype/shape/finiteness differs: ' + name)
    probabilities = arrays['probabilities']
    require(np.all((probabilities >= 0) & (probabilities <= 1))
            and np.all(arrays['reconstruction_error'] >= 0), 'Invalid probability or reconstruction MSE.')
    require(arrays['native_frame_scores'].dtype == np.float64
            and arrays['native_frame_scores'].shape == (n,)
            and np.all(np.isfinite(arrays['native_frame_scores']))
            and arrays['native_votes'].dtype == np.int32 and arrays['native_votes'].shape == (n,),
            'Native prediction dtype/shape/finiteness differs.')
    require(np.array_equal(arrays['native_votes'], prepared['votes'])
            and np.all(arrays['native_votes'] > 0), 'Native positive coverage changed.')
    import torch
    cpu = torch.from_numpy(arrays['fused_logits'].copy()).sigmoid().numpy()
    stable = np.asarray([1 / (1 + math.exp(-float(x))) if x >= 0
                         else math.exp(float(x)) / (1 + math.exp(float(x)))
                         for x in arrays['fused_logits']], dtype=np.float32)
    difference_cpu = float(np.max(np.abs(probabilities.astype(np.float64) - cpu.astype(np.float64))))
    difference_stable = float(np.max(np.abs(probabilities.astype(np.float64) - stable.astype(np.float64))))
    require(difference_cpu <= SIGMOID_ATOL and difference_stable <= SIGMOID_ATOL,
            'Archived probability disagrees with prefrozen sigmoid tolerance.')
    sums = np.zeros(n, np.float64)
    counts = np.zeros(n, np.int32)
    for left, right, probability in zip(prepared['lefts'], prepared['rights'], probabilities):
        sums[left:right] += float(probability)
        counts[left:right] += 1
    require(np.array_equal(counts, prepared['votes']), 'Independent coverage replay differs.')
    replay = sums / counts
    require(equal_f64_bits(arrays['native_frame_scores'], replay),
            'Native frame probability means are not bit-exact float64 replay.')
    return {'native_frames': n, 'windows': w, 'bitexact_native_replay': True,
            'sigmoid_max_abs_difference_CPU_F32': difference_cpu,
            'sigmoid_max_abs_difference_stable_F64_rounded_F32': difference_stable}


def timestamp(value):
    require(isinstance(value, str), 'Missing UTC chronology value.')
    parsed = datetime.fromisoformat(value)
    require(parsed.tzinfo is not None and parsed.utcoffset().total_seconds() == 0,
            'Chronology must be explicit UTC.')
    return parsed


def require_false(record, fields):
    require(all(record.get(name) is False for name in fields), 'Reference/training/metric scope changed.')


def validate_raw_identity(before, after, baseline, path):
    require(isinstance(before, dict) and before == after
            and set(before) == {'sha256', 'device', 'inode', 'bytes', 'mtime_ns'},
            'Raw before/after identity differs or is incomplete.')
    require(all(before.get(key) == baseline.get(key) for key in ('sha256', 'bytes', 'mtime_ns')),
            'Raw prediction identity differs from source baseline.')
    for key in ('device', 'inode', 'bytes', 'mtime_ns'):
        integer(before[key], 'Raw ' + key)
    stat = Path(path).stat()
    require((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            == tuple(before[k] for k in ('device', 'inode', 'bytes', 'mtime_ns')),
            'Current raw source identity differs from inference evidence.')


def validate_top_registry(registry, manifest_path, manifest, test_ids, started_utc):
    require(registry.get('schema') == 'ucf_dense_test_predictions_v1'
            and registry.get('purpose') == 'ucf_dense_fixed12_test_predictions'
            and registry.get('status') == 'completed' and registry.get('passed') is True,
            'All dense test predictions must be completely sealed before audit.')
    require(registry.get('execution_manifest') == str(manifest_path)
            and registry.get('execution_manifest_sha256') == file_hash(manifest_path)
            and registry.get('source_execution_manifest') == manifest['source_execution_manifest']
            and registry.get('source_execution_sha256') == manifest['source_execution_sha256']
            and registry.get('prepared_protocol') == manifest['prepared_protocol']
            and registry.get('prepared_protocol_sha256') == manifest['prepared_protocol_sha256'],
            'Prediction registry belongs to a different execution/source/protocol.')
    for key, expected in (('model_count', 12), ('parents_per_model', 290),
                          ('parent_predictions', 3480), ('test_windows', 442776), ('batch_size', 4)):
        require(type(registry.get(key)) is int and registry[key] == expected,
                'Incomplete prediction registry total: ' + key)
    require(len(test_ids) == 290 and len(set(test_ids)) == 290
            and [m.get('id') for m in registry.get('models', [])] == MODEL_IDS,
            'The complete ordered twelve-model/290-parent matrix is mandatory.')
    require_false(registry, ('actual_reference_values_accessed', 'training_performed', 'anomaly_metrics_computed'))
    require(timestamp(registry['started_utc']) <= timestamp(registry['test_forward_started_utc'])
            <= timestamp(registry['completed_utc']) <= timestamp(started_utc),
            'Prediction seal must precede audit start.')


def validate_parent_record(record, summary, entry, task, gate_time, model_start, model_end):
    sid = entry['sample_id']
    require(record.get('schema') == 'ucf_dense_parent_predictions_v1'
            and record.get('model_id') == task['id'] and record.get('sample_id') == sid
            and record.get('split') == summary.get('split') == 'test'
            and record.get('video_path') == entry['video_path']
            and record.get('passed') is summary.get('passed') is True
            and record.get('complete_EOF_consumed') is True, 'Parent identity/scope/EOF failed.')
    for key, expected in (('window_count', entry['windows']), ('native_frame_count', entry['native_frames']),
                          ('batch_size', 4), ('final_batch_size', ((entry['windows'] - 1) % 4) + 1)):
        require(type(record.get(key)) is int and record[key] == expected, 'Parent count/batch changed: ' + key)
        if key in ('window_count', 'native_frame_count'):
            require(summary.get(key) == expected, 'Parent summary count differs.')
    for own_path, own_sha, prepared_path, prepared_sha in (
        ('prepared_windows_path', 'prepared_windows_sha256', 'windows_path', 'windows_sha256'),
        ('timeline_path', 'timeline_sha256', 'timeline_path', 'timeline_sha256'),
        ('input_audit_path', 'input_audit_sha256', 'input_audit_path', 'input_audit_sha256')):
        require(record.get(own_path) == entry[prepared_path] and record.get(own_sha) == entry[prepared_sha],
                'Parent prepared native support dependency changed.')
    require(record.get('archive_path') == summary.get('archive_path')
            and record.get('archive_sha256') == summary.get('archive_sha256')
            and record.get('checkpoint_sha256') == task['checkpoint_sha256']
            and record.get('model_state_after') == task['model_state_sha256']
            and record.get('fusion_mask') == task['fusion_mask'], 'Parent payload/checkpoint/mask changed.')
    require_false(record, ('actual_reference_values_accessed', 'training_performed'))
    require(timestamp(gate_time) < timestamp(model_start) <= timestamp(record['completed_utc'])
            <= timestamp(model_end), 'Parent/model chronology violates pre-test witness gate.')


def exclusive_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def run(args):
    # The shared reader imports no dense adapter/aggregator; it hashes dedicated
    # reference files without parsing their values and preserves disclosure.
    from vad.ucf_dense_execution_20261023 import read_dense_execution

    started = now()
    monotonic_start = time.monotonic()
    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {}

    def remember(path, expected=None):
        path = Path(path)
        digest = file_hash(path) if expected is None else expected
        verify_file(path, digest)
        if str(path) in artifacts:
            require(artifacts[str(path)] == digest, 'Conflicting consumed dependency identity.')
        artifacts[str(path)] = digest
        return path

    manifest_path = args.execution_manifest.resolve()
    registry_path = args.prediction_registry.resolve()
    audit_plan = {'schema': SCHEMA, 'purpose': PURPOSE, 'started_utc': started,
        'execution_manifest': str(manifest_path), 'execution_manifest_sha256': file_hash(manifest_path),
        'prediction_registry': str(registry_path), 'prediction_registry_sha256': file_hash(registry_path),
        'script_path': str(Path(__file__).resolve()), 'script_sha256': file_hash(__file__),
        'sigmoid_atol': SIGMOID_ATOL, 'native_replay_comparison': 'bitexact_float64',
        'actual_reference_values_accessed': False, 'GPU_used': False, 'model_inference_performed': False}
    exclusive_json(output / 'audit_plan.json', audit_plan)
    try:
        freeze_path = ROOT / 'reports/ucf_dense_execution_preparation_20261023/prediction_audit_numeric_freeze.json'
        remember(freeze_path, FREEZE_SHA)
        manifest, source, protocol = read_dense_execution(manifest_path)
        require(manifest['model_ids'] == MODEL_IDS and manifest['sigmoid_atol'] == SIGMOID_ATOL,
                'Prefrozen model/numeric contract changed.')
        require(str(Path(__file__).resolve()) in manifest['execution_sources']
                and manifest['evidence_sha256'].get(str(Path(__file__).resolve())) == file_hash(__file__),
                'Independent replay executable must be sealed before inference.')
        for path, digest in manifest['evidence_sha256'].items():
            remember(path, digest)
        remember(manifest_path, audit_plan['execution_manifest_sha256'])
        remember(registry_path, audit_plan['prediction_registry_sha256'])
        remember(manifest['source_execution_manifest'], manifest['source_execution_sha256'])
        remember(manifest['prepared_protocol'], manifest['prepared_protocol_sha256'])
        records = [entry for entry in protocol['parents'] if entry['split'] == 'test']
        test_ids = [entry['sample_id'] for entry in records]
        require(len(records) == 290 and len(set(test_ids)) == 290
                and sum(e['native_frames'] for e in records) == 1111808
                and sum(e['windows'] for e in records) == 36898, 'Frozen native parent totals changed.')
        views = protocol['test_content_views']
        require(views['official_test_sample_ids'] == test_ids
                and len(views['canonical_test_sample_ids']) == 289
                and len(set(views['canonical_test_sample_ids'])) == 289
                and set(views['canonical_test_sample_ids']) < set(test_ids)
                and views['content_groups'] == source['content_groups'], '290/289 content views changed.')
        registry = read(registry_path)
        validate_top_registry(registry, manifest_path, manifest, test_ids, started)
        prediction_root = registry_path.parent
        require(registry_path.name == 'prediction_registry.json'
                and registry['inference_plan_path'] == str(prediction_root / 'inference_plan.json')
                and registry['validation_witness_gate_path'] == str(prediction_root / 'validation_witness_gate.json'),
                'Unexpected immutable prediction root or gate paths.')
        plan_path = remember(registry['inference_plan_path'], registry['inference_plan_sha256'])
        gate_path = remember(registry['validation_witness_gate_path'], registry['validation_witness_gate_sha256'])
        plan, gate = read(plan_path), read(gate_path)
        require(plan.get('schema') == 'ucf_dense_test_prediction_plan_v1'
                and plan.get('purpose') == registry['purpose'] and plan.get('model_ids') == MODEL_IDS
                and plan.get('test_parents') == test_ids and plan.get('batch_size') == 4
                and plan.get('parent_predictions_planned') == 3480 and plan.get('test_windows_planned') == 442776
                and plan.get('output_archive_keys') == sorted(PAYLOAD_FIELDS)
                and plan.get('validation_witness_required_before_any_test_forward') is True,
                'Inference plan did not freeze complete native prediction membership.')
        for name, expected in (('execution_manifest', str(manifest_path)),
                ('execution_manifest_sha256', file_hash(manifest_path)),
                ('source_execution_manifest', manifest['source_execution_manifest']),
                ('source_execution_sha256', manifest['source_execution_sha256']),
                ('prepared_protocol', manifest['prepared_protocol']),
                ('prepared_protocol_sha256', manifest['prepared_protocol_sha256'])):
            require(plan.get(name) == expected, 'Inference plan execution identity changed.')
        require_false(plan, ('training_performed', 'actual_reference_values_accessed', 'anomaly_metrics_computed'))
        remember(plan['script_path'], plan['script_sha256'])
        require(manifest['evidence_sha256'].get(plan['script_path']) == plan['script_sha256'],
                'Actual inference executable was not frozen.')
        require(gate.get('schema') == 'ucf_dense_validation_witness_gate_v1'
                and gate.get('purpose') == 'all12_exact_prior_GPU_QA_replay_before_test'
                and gate.get('status') == 'completed' and gate.get('passed') is True
                and gate.get('batch_size') == 4 and gate.get('models_planned') == MODEL_IDS
                and [r.get('id') for r in gate.get('model_results', [])] == MODEL_IDS,
                'Complete prior validation GPU witness gate is required.')
        require_false(gate, ('test_forward_performed', 'actual_reference_values_accessed',
                             'training_performed', 'anomaly_metrics_computed'))
        require(timestamp(registry['started_utc']) <= timestamp(plan['created_utc'])
                <= timestamp(gate['completed_utc']) < timestamp(registry['test_forward_started_utc']),
                'All twelve validation witnesses must seal before any test forward.')
        require(gate.get('prior_GPU_QA_report') == manifest['validation_gpu_qa_report']
                and gate.get('prior_GPU_QA_report_sha256') == manifest['validation_gpu_qa_sha256'],
                'Prior GPU QA witness baseline changed.')
        prior_path = remember(manifest['validation_gpu_qa_report'], manifest['validation_gpu_qa_sha256'])
        prior_plan_path = remember(manifest['validation_gpu_qa_plan'], manifest['validation_gpu_qa_plan_sha256'])
        prior, prior_plan = read(prior_path), read(prior_plan_path)
        require(gate['validation_inputs'] == prior_plan['validation_inputs']
                and len(gate['validation_inputs']) == 12, 'Witness input tensor membership/order changed.')
        by_id = {entry['sample_id']: entry for entry in protocol['parents']}
        require(gate['input_tensors_path'] == str(prediction_root / 'validation_witness' / 'witness_inputs.npz'),
                'Witness inputs must be the freshly sealed inference payload.')
        input_path = remember(gate['input_tensors_path'], gate['input_tensors_sha256'])
        input_arrays = load_npz(input_path, gate['input_tensors_sha256'])
        require(set(input_arrays) == {'video'} and input_arrays['video'].dtype == np.float32
                and input_arrays['video'].shape == (12, 3, 16, 224, 224)
                and np.all(np.isfinite(input_arrays['video']))
                and np.all((input_arrays['video'] >= 0) & (input_arrays['video'] <= 1)),
                'Saved validation witness tensor stream changed.')
        for identity, pixels in zip(gate['validation_inputs'], input_arrays['video']):
            require(by_id[identity['sample_id']]['split'] == 'val'
                    and hashlib.sha256(pixels.tobytes(order='C')).hexdigest() == identity['input_tensor_sha256'],
                    'Saved validation witness tensor identity differs.')
        del input_arrays
        witness_ids = list(dict.fromkeys(identity['sample_id'] for identity in gate['validation_inputs']))
        require(len(witness_ids) == 4 and [r['sample_id'] for r in gate['raw_inputs']] == witness_ids,
                'Witness raw-input membership changed.')
        for raw in gate['raw_inputs']:
            entry = by_id[raw['sample_id']]
            validate_raw_identity(raw['raw_before'], raw['raw_after'],
                                  source['raw_input_identity'][entry['video_path']], entry['video_path'])
        tasks = {task['id']: task for task in source['models']}
        prior_models = {item['id']: item for item in prior['model_results']}
        for witness in gate['model_results']:
            task = tasks[witness['id']]
            old = prior_models[witness['id']]
            require(witness.get('passed') is True and witness.get('exact_prior_GPU_QA_match') is True
                    and witness.get('window_count') == 12
                    and witness.get('checkpoint_sha256') == task['checkpoint_sha256']
                    and witness.get('model_state_before') == witness.get('model_state_after') == task['model_state_sha256']
                    and witness.get('prior_path') == old['path'] and witness.get('prior_sha256') == old['sha256'],
                    'Validation witness model/checkpoint identity failed.')
            require(witness['path'] == str(prediction_root / 'validation_witness' / (task['id'] + '.npz')),
                    'Witness output must be the freshly sealed inference archive.')
            actual = load_npz(remember(witness['path'], witness['sha256']), witness['sha256'])
            expected = load_npz(remember(old['path'], old['sha256']), old['sha256'])
            require(set(actual) == set(expected) == {'fused_logits', 'visual_logits', 'reconstruction_error', 'probabilities'},
                    'Validation witness output array schema changed.')
            for name in actual:
                require(actual[name].dtype == expected[name].dtype == np.float32
                        and actual[name].shape == expected[name].shape == (12,)
                        and np.all(np.isfinite(actual[name]))
                        and np.array_equal(actual[name].view(np.uint32), expected[name].view(np.uint32)),
                        'A validation GPU witness no longer exactly matches its prior output.')

        prepared_cache = {}
        for entry in records:
            for name, digest in (('input_audit_path', 'input_audit_sha256'),
                                  ('timeline_path', 'timeline_sha256'), ('windows_path', 'windows_sha256')):
                remember(entry[name], entry[digest])
            prepared_cache[entry['sample_id']] = verify_prepared(
                load_npz(entry['windows_path'], entry['windows_sha256']), entry['native_frames'], entry['windows'])
        model_reports = []
        previous_model_end = registry['test_forward_started_utc']
        for model_summary in registry['models']:
            mid = model_summary['id']
            task = tasks[mid]
            model_path = prediction_root / 'models' / mid / 'model_registry.json'
            require(model_summary.get('path') == str(model_path), 'Unexpected model registry location.')
            remember(model_path, model_summary['sha256'])
            model = read(model_path)
            require(model.get('schema') == 'ucf_dense_model_predictions_v1'
                    and model.get('purpose') == 'ucf_dense_fixed12_model_test_predictions'
                    and model.get('status') == 'completed' and model.get('passed') is model_summary.get('passed') is True
                    and model.get('id') == mid and model.get('epoch') == task['epoch'] == 10
                    and model.get('global_step') == task['global_step'] == 1590
                    and model.get('fusion_mask') == task['fusion_mask'], 'Model scope/checkpoint mask changed.')
            for key, expected_value in (('checkpoint_sha256', task['checkpoint_sha256']),
                    ('model_state_before', task['model_state_sha256']), ('model_state_after', task['model_state_sha256']),
                    ('parent_count', 290), ('windows', 36898), ('native_frames', 1111808)):
                require(model.get(key) == model_summary.get(key) == expected_value,
                        'Incomplete model identity/total: ' + key)
            require(model.get('execution_manifest_sha256') == file_hash(manifest_path)
                    and model.get('validation_witness_gate_path') == str(gate_path)
                    and model.get('validation_witness_gate_sha256') == registry['validation_witness_gate_sha256'],
                    'Model changed the execution or pre-test witness gate.')
            require_false(model, ('actual_reference_values_accessed', 'training_performed', 'anomaly_metrics_computed'))
            require(timestamp(previous_model_end) <= timestamp(model['started_utc'])
                    <= timestamp(model['completed_utc']) <= timestamp(registry['completed_utc']),
                    'Sequential model seal chronology changed.')
            parents = model.get('parents', [])
            require(len(parents) == 290 and [p.get('sample_id') for p in parents] == test_ids,
                    'Model parent matrix is missing, duplicated or reordered.')
            max_cpu = max_stable = 0.0
            previous_parent_end = model['started_utc']
            for summary, entry in zip(parents, records):
                sid = entry['sample_id']
                parent_path = model_path.parent / 'parents' / (sid + '.json')
                archive_path = parent_path.with_suffix('.npz')
                require(summary.get('path') == str(parent_path) and summary.get('archive_path') == str(archive_path),
                        'Parent payload location changed.')
                remember(parent_path, summary['sha256'])
                parent = read(parent_path)
                validate_parent_record(parent, summary, entry, task, gate['completed_utc'],
                                       model['started_utc'], model['completed_utc'])
                require(timestamp(previous_parent_end) <= timestamp(parent['completed_utc']),
                        'Parent seal order changed.')
                previous_parent_end = parent['completed_utc']
                validate_raw_identity(parent['raw_before'], parent['raw_after'],
                                      source['raw_input_identity'][entry['video_path']], entry['video_path'])
                remember(archive_path, summary['archive_sha256'])
                payload = load_npz(archive_path, summary['archive_sha256'])
                require(parent.get('archive_arrays') == {key: {'dtype': str(value.dtype), 'shape': list(value.shape)}
                        for key, value in payload.items()}, 'Parent archive dtype/shape registry changed.')
                checked = verify_payload(payload, prepared_cache[sid])
                max_cpu = max(max_cpu, checked['sigmoid_max_abs_difference_CPU_F32'])
                max_stable = max(max_stable, checked['sigmoid_max_abs_difference_stable_F64_rounded_F32'])
            model_reports.append({'id': mid, 'parents': 290, 'native_frames': 1111808, 'windows': 36898,
                'bitexact_native_replay': True, 'checkpoint_sha256': task['checkpoint_sha256'],
                'model_state_before': task['model_state_sha256'], 'model_state_after': task['model_state_sha256'],
                'sigmoid_max_abs_difference_CPU_F32': max_cpu,
                'sigmoid_max_abs_difference_stable_F64_rounded_F32': max_stable})
            previous_model_end = model['completed_utc']
            print(json.dumps({'model': mid, 'parents_replayed': 290, 'native_frames': 1111808,
                              'bitexact_native_replay': True}), flush=True)
        for path, digest in artifacts.items():
            verify_file(path, digest)
        completed = now()
        require(timestamp(started) <= timestamp(completed), 'Audit completion clock moved backwards.')
        result = {'schema': SCHEMA, 'purpose': PURPOSE, 'status': 'completed', 'passed': True,
            'started_utc': started, 'completed_utc': completed, 'elapsed_seconds': time.monotonic() - monotonic_start,
            'execution_manifest': str(manifest_path), 'execution_manifest_sha256': file_hash(manifest_path),
            'prediction_registry': str(registry_path), 'prediction_registry_sha256': file_hash(registry_path),
            'inference_plan_path': str(plan_path), 'inference_plan_sha256': artifacts[str(plan_path)],
            'validation_witness_gate_path': str(gate_path), 'validation_witness_gate_sha256': artifacts[str(gate_path)],
            'model_count': 12, 'parents_per_model': 290, 'native_frames_per_model': 1111808,
            'windows_per_model': 36898, 'parent_archives_replayed': 3480,
            'official_parent_view': 290, 'canonical_parent_view': 289, 'models': model_reports,
            'complete_archive_replay': True, 'artifact_sha256': artifacts,
            'numeric_contract_freeze_sha256': FREEZE_SHA, 'sigmoid_atol': SIGMOID_ATOL,
            'native_comparison': 'bitexact_float64',
            'chronology': {'all_test_predictions_sealed_before_audit': True,
                'validation_witness_complete_before_first_test_forward': True,
                'witness_completed_utc': gate['completed_utc'],
                'first_test_forward_utc': registry['test_forward_started_utc'],
                'prediction_seal_completed_utc': registry['completed_utc']},
            'actual_reference_values_accessed': False, 'GPU_used': False, 'model_inference_performed': False,
            'training_performed': False, 'anomaly_metrics_computed': False,
            'production_dense_adapter_or_aggregator_imported': False,
            'scope': 'CPU archive/hash/provenance replay only. Witness/model states are authenticated saved evidence; no independent GPU forwards. Source metadata reader parses assignment objects but accesses its structural whitelist; dedicated temporal references are byte-hashed without parsing values.'}
        exclusive_json(output / 'report.json', result)
        return result
    except BaseException as exc:
        exclusive_json(output / 'failure.json', {'schema': SCHEMA, 'purpose': PURPOSE, 'passed': False,
            'started_utc': started, 'failed_utc': now(), 'error_type': type(exc).__name__, 'error': str(exc),
            'actual_reference_values_accessed': False, 'GPU_used': False, 'model_inference_performed': False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution-manifest', type=Path, required=True)
    parser.add_argument('--prediction-registry', type=Path, required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()

