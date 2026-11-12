#!/usr/bin/env python3
"""Frozen twelve-model dense test predictions; no labels, fitting or metrics.

All twelve models must exactly reproduce the previously sealed validation GPU
witnesses before the first test forward. Every test parent is streamed to EOF,
and a model or final registry is published only after complete fixed membership.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from vad.study_checkpoint import frozen_model_hash
from vad.ucf_dense_data_20261023 import (
    build_timeline, dense_windows, iter_verified_clips, overlap_mean_probabilities,
)
from vad.ucf_source_contract_20261023 import load_frozen_task
from vad.utils import amp_dtype, autocast_context, seed_everything

MODEL_IDS = [f's{seed}-{variant}' for seed in (42, 43, 44) for variant in 'ABCD']
WITNESS_PARENTS = ('sample_044c25b5a9133a31', 'sample_61d6168449515acb',
                   'sample_341f36e5d3ed0d3c', 'sample_6edae8dc9ab5572e')
RAW_KEYS = ('fused_logits', 'visual_logits', 'reconstruction_error', 'probabilities')
ARCHIVE_KEYS = set(RAW_KEYS) | {'native_frame_scores', 'native_votes'}
BATCH_SIZE = 4


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def pin(path, expected):
    if (not Path(path).is_absolute() or Path(path).is_symlink() or Path(path).resolve() != Path(path)
            or not isinstance(expected, str) or file_hash(path) != expected):
        raise ValueError('Pinned input changed: ' + str(path))


def atomic_file(path, writer, *, replace=False):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def publish_json(path, value, *, replace=False):
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    atomic_file(path, lambda stream: stream.write(payload), replace=replace)


def publish_npz(path, arrays):
    atomic_file(path, lambda stream: np.savez_compressed(stream, **arrays))


def raw_identity(path, baseline):
    """Full SHA and unaliased inode/stat identity, before and after hashing."""
    path = Path(path)
    if not path.is_absolute() or path.is_symlink() or path.resolve() != path or not path.is_file():
        raise ValueError('Require an unaliased raw source file.')
    before = path.stat()
    digest = file_hash(path)
    after = path.stat()
    first = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    last = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if (first != last or before.st_size != baseline['bytes'] or before.st_mtime_ns != baseline['mtime_ns']
            or digest != baseline['sha256']):
        raise ValueError('Raw source differs from frozen identity before/during hashing.')
    return {'sha256': digest, 'device': before.st_dev, 'inode': before.st_ino,
            'bytes': before.st_size, 'mtime_ns': before.st_mtime_ns}


def assert_state(model, task):
    state = frozen_model_hash(model)
    if (state != task['model_state_sha256'] or model.training
            or any(parameter.requires_grad for parameter in model.parameters())
            or model.fusion_mask != task['fusion_mask']):
        raise ValueError('Frozen model state, evaluation mode or fusion mask changed: ' + task['id'])
    return state


def prepared_native(entry):
    for path_key, hash_key in (('input_audit_path', 'input_audit_sha256'),
                               ('timeline_path', 'timeline_sha256'), ('windows_path', 'windows_sha256')):
        pin(entry[path_key], entry[hash_key])
    parent = read(entry['input_audit_path'])
    if (parent.get('passed') is not True or parent.get('sample_id') != entry['sample_id']
            or parent.get('split') != entry['split'] or parent.get('video_path') != entry['video_path']):
        raise ValueError('Prepared native parent identity or pass changed.')
    with np.load(entry['timeline_path'], allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    header = parent['pyav']['header']
    base = header['time_base']
    timeline = build_timeline(arrays['pts'], arrays['time_base_num'], arrays['time_base_den'],
        pts_present=arrays['pts_present'], durations=arrays['duration_ticks'],
        duration_present=arrays['duration_present'], stream_start_time=header['start_time_ticks'],
        stream_time_base=Fraction(base['numerator'], base['denominator']) if base else None)
    windows = dense_windows(timeline)
    if len(timeline.pts) != entry['native_frames'] or len(windows) != entry['windows']:
        raise ValueError('Prepared parent native/window counts changed.')
    with np.load(entry['windows_path'], allow_pickle=False) as saved:
        comparisons = {
            'native_ordinal0': np.arange(len(timeline.pts), dtype=np.int64),
            'window_index': np.arange(len(windows), dtype=np.int64),
            'native_support_start0': np.asarray([w.support_start0 for w in windows], np.int64),
            'native_support_stop0': np.asarray([w.support_stop0 for w in windows], np.int64),
            'selected_ordinals0': np.asarray([w.selected_ordinals0 for w in windows], np.int64),
            'requested_times': np.asarray([w.requested_times for w in windows], np.float64),
            'sampled_times': np.asarray([w.sampled_times for w in windows], np.float64),
            'repeated': np.asarray([w.repeated for w in windows], bool),
            'outside_interval': np.asarray([w.outside_interval for w in windows], bool),
        }
        for key, expected in comparisons.items():
            if saved[key].dtype != expected.dtype or not np.array_equal(saved[key], expected):
                raise ValueError('Prepared/source-compatible sampling changed: ' + key)
    return arrays, timeline, windows


@torch.inference_mode()
def forward_batch(model, clips, device, dtype):
    if not 1 <= len(clips) <= BATCH_SIZE:
        raise ValueError('Fixed dense inference batches contain one to four windows.')
    video = torch.stack(clips).to(device)
    # Preserve GPU QA operation order and float32 conversion before sigmoid.
    with autocast_context(device, dtype):
        output = model.detection(model.encode(video), video)
        logits = output['fused_logits'].float().reshape(-1)
        visual = output['visual_logits'].float().reshape(-1)
        reconstruction = output['reconstruction_error'].float().reshape(-1)
        probabilities = logits.sigmoid()
    result = torch.stack([logits, visual, reconstruction, probabilities], dim=1).cpu()
    if result.dtype != torch.float32 or result.shape != (len(clips), 4) or not torch.isfinite(result).all():
        raise ValueError('Nonfinite, wrongly shaped or non-float32 GPU output.')
    return result.numpy()


def check_archive(arrays, window_count, native_count):
    if set(arrays) != ARCHIVE_KEYS:
        raise ValueError('Unexpected prediction archive membership.')
    for key in RAW_KEYS:
        value = arrays[key]
        if value.dtype != np.float32 or value.shape != (window_count,) or not np.all(np.isfinite(value)):
            raise ValueError('Invalid float32 raw prediction: ' + key)
    if np.any(arrays['probabilities'] < 0) or np.any(arrays['probabilities'] > 1):
        raise ValueError('Invalid stored probability range.')
    if np.any(arrays['reconstruction_error'] < 0):
        raise ValueError('Negative reconstruction error.')
    scores, votes = arrays['native_frame_scores'], arrays['native_votes']
    if (scores.dtype != np.float64 or scores.shape != (native_count,) or not np.all(np.isfinite(scores))
            or np.any(scores < 0) or np.any(scores > 1)
            or votes.dtype != np.int32 or votes.shape != (native_count,) or np.any(votes <= 0)):
        raise ValueError('Invalid complete native score/vote stream.')


def collect_witness_clips(protocol, source, qa_plan):
    by_id = {entry['sample_id']: entry for entry in protocol['parents']}
    clips, identities, raw_evidence = [], [], []
    for sid in WITNESS_PARENTS:
        entry = by_id[sid]
        if entry['split'] != 'val':
            raise ValueError('GPU witnesses must all remain validation inputs.')
        baseline = source['raw_input_identity'][entry['video_path']]
        before = raw_identity(entry['video_path'], baseline)
        arrays, timeline, windows = prepared_native(entry)
        wanted = {0, len(windows) // 2, len(windows) - 1}
        for clip in iter_verified_clips(entry['video_path'], timeline, windows,
                rgb_sha256=arrays['rgb_sha256'], widths=arrays['width'], heights=arrays['height']):
            if clip['window_index'] in wanted:
                pixels = clip['video']
                clips.append(pixels)
                identities.append({'sample_id': sid, 'window_index': clip['window_index'],
                    'native_support0': list(clip['native_support0']),
                    'sampled_ordinals0': clip['sampled_ordinals0'].tolist(),
                    'input_tensor_sha256': hashlib.sha256(pixels.numpy().tobytes()).hexdigest()})
        after = raw_identity(entry['video_path'], baseline)
        if before != after:
            raise ValueError('Validation witness raw identity changed during EOF replay.')
        raw_evidence.append({'sample_id': sid, 'raw_before': before, 'raw_after': after})
    if len(clips) != 12 or identities != qa_plan['validation_inputs']:
        raise ValueError('The exact ordered twelve validation GPU witnesses changed.')
    return clips, identities, raw_evidence


def witness_gate(output, manifest, source, protocol, device, status, update):
    pin(manifest['validation_gpu_qa_plan'], manifest['validation_gpu_qa_plan_sha256'])
    pin(manifest['validation_gpu_qa_report'], manifest['validation_gpu_qa_sha256'])
    plan = read(manifest['validation_gpu_qa_plan'])
    qa = read(manifest['validation_gpu_qa_report'])
    if (qa.get('passed') is not True or qa.get('test_forward_performed') is not False
            or qa.get('models') != MODEL_IDS or plan.get('models') != MODEL_IDS
            or plan.get('batch_size') != BATCH_SIZE or qa.get('batch_size') != BATCH_SIZE):
        raise ValueError('Complete fixed twelve-model prior validation GPU QA is required.')
    expected_models = {item['id']: item for item in qa['model_results']}
    if (len(expected_models) != 12 or [item['id'] for item in qa['model_results']] != MODEL_IDS
            or qa['validation_inputs'] != plan['validation_inputs']):
        raise ValueError('All twelve prior GPU witness output archives are required.')
    clips, identity, raw_evidence = collect_witness_clips(protocol, source, plan)
    directory = output / 'validation_witness'
    directory.mkdir()
    input_path = directory / 'witness_inputs.npz'
    publish_npz(input_path, {'video': torch.stack(clips).numpy()})
    results = []
    for task in source['models']:
        status.update({'phase': 'validation_witness', 'current_model': task['id'],
                       'witness_models_completed': len(results)})
        update()
        model, config, tokenizer = load_frozen_task(task, source, device)
        seed_everything(task['seed'], bool(config['training'].get('deterministic', True)))
        dtype = amp_dtype(device, config['training'].get('precision', 'auto'))
        before = assert_state(model, task)
        expected = expected_models[task['id']]
        pin(expected['path'], expected['sha256'])
        if (expected.get('passed') is not True or expected.get('exact_repeat') is not True
                or expected['checkpoint_sha256'] != task['checkpoint_sha256']
                or expected['model_state_before'] != before or expected['model_state_after'] != before):
            raise ValueError('Prior GPU witness checkpoint/state identity differs.')
        values = np.concatenate([forward_batch(model, clips[start:start + BATCH_SIZE], device, dtype)
                                 for start in range(0, 12, BATCH_SIZE)], axis=0)
        arrays = {key: values[:, column].copy() for column, key in enumerate(RAW_KEYS)}
        with np.load(expected['path'], allow_pickle=False) as archive:
            if set(archive.files) != set(RAW_KEYS) or any(archive[key].dtype != np.float32
                    or not np.array_equal(archive[key], arrays[key]) for key in RAW_KEYS):
                raise ValueError('Validation GPU witness outputs do not reproduce exactly: ' + task['id'])
        after = assert_state(model, task)
        path = directory / (task['id'] + '.npz')
        publish_npz(path, arrays)
        results.append({'id': task['id'], 'checkpoint_sha256': task['checkpoint_sha256'],
            'model_state_before': before, 'model_state_after': after, 'saved_precision_preference': config['training'].get('precision', 'auto'),
            'actual_autocast_dtype': str(dtype), 'exact_prior_GPU_QA_match': True,
            'prior_path': expected['path'], 'prior_sha256': expected['sha256'],
            'path': str(path), 'sha256': file_hash(path), 'window_count': 12, 'passed': True})
        print(json.dumps({'phase': 'validation_witness', 'model': task['id'], 'passed': True}), flush=True)
        del model, tokenizer, values
        gc.collect()
        torch.cuda.empty_cache()
    gate = {'schema': 'ucf_dense_validation_witness_gate_v1', 'purpose': 'all12_exact_prior_GPU_QA_replay_before_test',
        'passed': True, 'status': 'completed', 'completed_utc': now(), 'batch_size': BATCH_SIZE,
        'models_planned': MODEL_IDS, 'model_results': results, 'validation_inputs': identity,
        'input_tensors_path': str(input_path), 'input_tensors_sha256': file_hash(input_path),
        'raw_inputs': raw_evidence, 'prior_GPU_QA_report': manifest['validation_gpu_qa_report'],
        'prior_GPU_QA_report_sha256': manifest['validation_gpu_qa_sha256'],
        'test_forward_performed': False, 'actual_reference_values_accessed': False,
        'training_performed': False, 'anomaly_metrics_computed': False}
    gate_path = output / 'validation_witness_gate.json'
    publish_json(gate_path, gate)
    del clips
    return gate_path, gate


def infer_parent(entry, model, task, source, device, dtype, destination, update_batch):
    if entry['split'] != 'test':
        raise ValueError('Only the complete fixed test parent inventory belongs in test inference.')
    baseline = source['raw_input_identity'][entry['video_path']]
    before = raw_identity(entry['video_path'], baseline)
    arrays, timeline, windows = prepared_native(entry)
    raw = np.empty((len(windows), 4), np.float32)
    clips, emitted = [], 0
    for clip in iter_verified_clips(entry['video_path'], timeline, windows,
            rgb_sha256=arrays['rgb_sha256'], widths=arrays['width'], heights=arrays['height']):
        if clip['window_index'] != emitted + len(clips):
            raise ValueError('Streaming dense window order changed.')
        clips.append(clip['video'])
        if len(clips) == BATCH_SIZE:
            values = forward_batch(model, clips, device, dtype)
            raw[emitted:emitted + len(clips)] = values
            emitted += len(clips)
            clips.clear()
            update_batch(emitted, len(windows))
    # Advancing the generator through StopIteration above authenticates EOF
    # before the final partial batch or any immutable parent archive is sealed.
    if clips:
        values = forward_batch(model, clips, device, dtype)
        raw[emitted:emitted + len(clips)] = values
        emitted += len(clips)
        clips.clear()
        update_batch(emitted, len(windows))
    if emitted != len(windows):
        raise ValueError('Incomplete dense window stream.')
    after = raw_identity(entry['video_path'], baseline)
    if after != before:
        raise ValueError('Test raw identity changed before/during/after full EOF inference.')
    state = assert_state(model, task)
    scores, votes = overlap_mean_probabilities(len(timeline.pts), windows, raw[:, 3])
    archived = {key: raw[:, column].copy() for column, key in enumerate(RAW_KEYS)}
    archived.update({'native_frame_scores': scores, 'native_votes': votes})
    check_archive(archived, len(windows), len(timeline.pts))
    archive_path = destination / (entry['sample_id'] + '.npz')
    record_path = destination / (entry['sample_id'] + '.json')
    publish_npz(archive_path, archived)
    record = {'schema': 'ucf_dense_parent_predictions_v1', 'model_id': task['id'],
        'sample_id': entry['sample_id'], 'split': 'test', 'video_path': entry['video_path'],
        'window_count': len(windows), 'native_frame_count': len(timeline.pts),
        'prepared_windows_path': entry['windows_path'], 'prepared_windows_sha256': entry['windows_sha256'],
        'timeline_path': entry['timeline_path'], 'timeline_sha256': entry['timeline_sha256'],
        'input_audit_path': entry['input_audit_path'], 'input_audit_sha256': entry['input_audit_sha256'],
        'archive_path': str(archive_path), 'archive_sha256': file_hash(archive_path),
        'archive_arrays': {key: {'dtype': str(value.dtype), 'shape': list(value.shape)} for key, value in archived.items()},
        'raw_before': before, 'raw_after': after, 'model_state_after': state,
        'checkpoint_sha256': task['checkpoint_sha256'], 'fusion_mask': task['fusion_mask'],
        'batch_size': BATCH_SIZE, 'final_batch_size': ((len(windows) - 1) % BATCH_SIZE) + 1,
        'complete_EOF_consumed': True, 'completed_utc': now(), 'passed': True,
        'actual_reference_values_accessed': False, 'training_performed': False}
    publish_json(record_path, record)
    return {'sample_id': entry['sample_id'], 'split': 'test', 'path': str(record_path),
        'sha256': file_hash(record_path), 'archive_path': str(archive_path), 'archive_sha256': record['archive_sha256'],
        'window_count': len(windows), 'native_frame_count': len(timeline.pts), 'passed': True}


def run(args):
    # The common contract verifies all immutable gates/pins without parsing
    # dedicated test-reference values. No score/reference loader is imported.
    from vad.ucf_dense_execution_20261023 import read_dense_execution
    started = time.monotonic()
    manifest_path = args.execution_manifest.resolve()
    manifest, source, protocol = read_dense_execution(manifest_path)
    if (manifest.get('model_ids') != MODEL_IDS or [task['id'] for task in source['models']] != MODEL_IDS
            or manifest.get('inference_batch_size') != BATCH_SIZE):
        raise ValueError('Require fixed ordered twelve-model matrix and batch size four.')
    parents = [entry for entry in protocol['parents'] if entry['split'] == 'test']
    inputs = [json.loads(line) for line in Path(source['input_paths']['test']).read_text().splitlines() if line.strip()]
    if (len(parents) != 290 or len({entry['sample_id'] for entry in parents}) != 290
            or [entry['sample_id'] for entry in parents] != [row['sample_id'] for row in inputs]):
        raise ValueError('All290 test inputs must preserve frozen membership/order.')
    if not torch.cuda.is_available():
        raise RuntimeError('Full dense inference requires CUDA; CPU fallback is forbidden.')
    device = torch.device('cuda:0')
    torch.set_num_threads(1)
    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=False)
    planned_windows = len(MODEL_IDS) * sum(entry['windows'] for entry in parents)
    status = {'purpose': 'ucf_dense_fixed12_test_predictions', 'status': 'running', 'phase': 'preflight',
        'started_utc': now(), 'pid': os.getpid(), 'models_planned': 12, 'models_completed': [],
        'parents_per_model': 290, 'parent_predictions_planned': 3480, 'parent_predictions_completed': 0,
        'test_windows_planned': planned_windows, 'test_windows_completed': 0,
        'current_model': None, 'current_parent': None, 'current_parent_windows_completed': 0,
        'witness_models_completed': 0, 'test_forward_started_utc': None, 'GPU_name': torch.cuda.get_device_name(device),
        'actual_reference_values_accessed': False, 'training_performed': False, 'anomaly_metrics_computed': False}
    test_clock = None

    def update():
        elapsed = time.monotonic() - started
        status['elapsed_seconds'] = elapsed
        status['updated_utc'] = now()
        completed = status['test_windows_completed']
        test_elapsed = time.monotonic() - test_clock if test_clock is not None else 0.0
        status['test_elapsed_seconds'] = test_elapsed
        status['test_windows_per_second'] = completed / test_elapsed if completed and test_elapsed else None
        status['estimated_test_seconds_remaining'] = ((planned_windows - completed) / status['test_windows_per_second']
            if status['test_windows_per_second'] else None)
        publish_json(output / 'status.json', status, replace=True)

    update()
    plan = {'schema': 'ucf_dense_test_prediction_plan_v1', 'purpose': status['purpose'], 'created_utc': now(),
        'execution_manifest': str(manifest_path), 'execution_manifest_sha256': file_hash(manifest_path),
        'source_execution_manifest': manifest['source_execution_manifest'], 'source_execution_sha256': manifest['source_execution_sha256'],
        'prepared_protocol': manifest['prepared_protocol'], 'prepared_protocol_sha256': manifest['prepared_protocol_sha256'],
        'script_path': str(Path(__file__).resolve()), 'script_sha256': file_hash(__file__),
        'model_ids': MODEL_IDS, 'test_parents': [entry['sample_id'] for entry in parents],
        'batch_size': BATCH_SIZE, 'parent_predictions_planned': 3480, 'test_windows_planned': planned_windows,
        'output_archive_keys': sorted(ARCHIVE_KEYS), 'validation_witness_required_before_any_test_forward': True,
        'training_performed': False, 'actual_reference_values_accessed': False, 'anomaly_metrics_computed': False,
        'structural_metadata_disclosure': 'The unchanged source checkpoint contract parses assignment objects containing targets but accesses only its metadata whitelist; dedicated temporal reference values are never parsed.'}
    publish_json(output / 'inference_plan.json', plan)
    inference_plan_sha256 = file_hash(output / 'inference_plan.json')
    models = []
    try:
        gate_path, gate = witness_gate(output, manifest, source, protocol, device, status, update)
        gate_sha256 = file_hash(gate_path)
        status['witness_models_completed'] = 12
        status['test_forward_started_utc'] = now()
        test_clock = time.monotonic()
        update()
        model_root = output / 'models'
        model_root.mkdir()
        for task in source['models']:
            model_started = now()
            status.update({'phase': 'test_inference', 'current_model': task['id'], 'model_parents_completed': 0,
                           'model_windows_completed': 0, 'current_parent': None})
            update()
            model, config, tokenizer = load_frozen_task(task, source, device)
            seed_everything(task['seed'], bool(config['training'].get('deterministic', True)))
            dtype = amp_dtype(device, config['training'].get('precision', 'auto'))
            before = assert_state(model, task)
            destination = model_root / task['id']
            destination.mkdir()
            (destination / 'parents').mkdir()
            records = []
            for entry in parents:
                status.update({'current_parent': entry['sample_id'], 'current_parent_windows_completed': 0,
                               'current_parent_windows_planned': entry['windows']})
                update()

                def batch_progress(completed, total):
                    delta = completed - status['current_parent_windows_completed']
                    status['current_parent_windows_completed'] = completed
                    status['test_windows_completed'] += delta
                    status['model_windows_completed'] += delta
                    update()

                record = infer_parent(entry, model, task, source, device, dtype, destination / 'parents', batch_progress)
                records.append(record)
                status['parent_predictions_completed'] += 1
                status['model_parents_completed'] = len(records)
                update()
                print(json.dumps({'phase': 'test_inference', 'model': task['id'], 'parents_completed': len(records),
                                  'parents_planned': 290, 'global_windows_completed': status['test_windows_completed']}), flush=True)
            after = assert_state(model, task)
            if len(records) != 290 or [r['sample_id'] for r in records] != plan['test_parents']:
                raise ValueError('A model cannot seal incomplete/reordered parent predictions.')
            model_registry = {'schema': 'ucf_dense_model_predictions_v1', 'purpose': 'ucf_dense_fixed12_model_test_predictions',
                'id': task['id'], 'passed': True, 'status': 'completed', 'started_utc': model_started, 'completed_utc': now(),
                'checkpoint_sha256': task['checkpoint_sha256'], 'model_state_before': before, 'model_state_after': after,
                'fusion_mask': task['fusion_mask'], 'epoch': task['epoch'], 'global_step': task['global_step'],
                'saved_precision_preference': config['training'].get('precision', 'auto'), 'actual_autocast_dtype': str(dtype),
                'parents': records, 'parent_count': 290, 'windows': sum(r['window_count'] for r in records),
                'native_frames': sum(r['native_frame_count'] for r in records),
                'execution_manifest_sha256': plan['execution_manifest_sha256'],
                'validation_witness_gate_path': str(gate_path), 'validation_witness_gate_sha256': gate_sha256,
                'actual_reference_values_accessed': False, 'training_performed': False, 'anomaly_metrics_computed': False}
            path = destination / 'model_registry.json'
            publish_json(path, model_registry)
            models.append({'id': task['id'], 'path': str(path), 'sha256': file_hash(path),
                'checkpoint_sha256': task['checkpoint_sha256'], 'model_state_before': before, 'model_state_after': after,
                'parent_count': 290, 'windows': model_registry['windows'], 'native_frames': model_registry['native_frames'], 'passed': True})
            status['models_completed'].append(task['id'])
            update()
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
        if (len(models) != 12 or [r['id'] for r in models] != MODEL_IDS
                or status['parent_predictions_completed'] != 3480 or status['test_windows_completed'] != planned_windows):
            raise ValueError('Final prediction registry requires all12×290 complete outputs.')
        # Reauthenticate the complete execution and all sealed outputs before
        # publishing the sole final receipt; partial jobs have no such registry.
        read_dense_execution(manifest_path)
        pin(output / 'inference_plan.json', inference_plan_sha256)
        pin(gate_path, gate_sha256)
        pin(gate['input_tensors_path'], gate['input_tensors_sha256'])
        for witness in gate['model_results']:
            pin(witness['path'], witness['sha256'])
        for item in models:
            pin(item['path'], item['sha256'])
            sealed = read(item['path'])
            for parent in sealed['parents']:
                pin(parent['path'], parent['sha256'])
                pin(parent['archive_path'], parent['archive_sha256'])
        result = {'schema': 'ucf_dense_test_predictions_v1', 'purpose': status['purpose'], 'status': 'completed', 'passed': True,
            'started_utc': status['started_utc'], 'test_forward_started_utc': status['test_forward_started_utc'],
            'completed_utc': now(), 'execution_manifest': str(manifest_path),
            'execution_manifest_sha256': plan['execution_manifest_sha256'],
            'source_execution_manifest': manifest['source_execution_manifest'], 'source_execution_sha256': manifest['source_execution_sha256'],
            'prepared_protocol': manifest['prepared_protocol'], 'prepared_protocol_sha256': manifest['prepared_protocol_sha256'],
            'inference_plan_path': str(output / 'inference_plan.json'), 'inference_plan_sha256': inference_plan_sha256,
            'validation_witness_gate_path': str(gate_path), 'validation_witness_gate_sha256': gate_sha256,
            'models': models, 'model_count': 12, 'parents_per_model': 290, 'parent_predictions': 3480,
            'test_windows': planned_windows, 'batch_size': BATCH_SIZE, 'GPU_name': status['GPU_name'],
            'actual_reference_values_accessed': False, 'training_performed': False, 'anomaly_metrics_computed': False,
            'elapsed_seconds': time.monotonic() - started}
        publish_json(output / 'prediction_registry.json', result)
        status.update({'status': 'completed', 'phase': 'completed', 'completed_utc': result['completed_utc'],
                       'current_model': None, 'current_parent': None})
        update()
        return result
    except BaseException as exc:
        status.update({'status': 'failed', 'failed_utc': now(), 'error_type': type(exc).__name__, 'error': str(exc)})
        update()
        raise


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument('--execution-manifest', required=True, type=Path)
    value.add_argument('--output-directory', required=True, type=Path)
    return value


if __name__ == '__main__':
    run(parser().parse_args())
