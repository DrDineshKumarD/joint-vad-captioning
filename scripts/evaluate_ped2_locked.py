#!/usr/bin/env python3
"""Locked Ped2 inference and separately invoked, reference-gated official scoring.

The infer subcommand imports neither reference readers nor metric helpers. It
archives every predeclared model's raw windows and native-frame probabilities
before producing a hash-bound prediction registry. The score subcommand checks
that registry and replays all overlap means before explicitly opening targets.
Existing outputs are never overwritten and failed runs retain their status.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from scripts.check_ped2_locked_validation import audit_locked_config
from scripts.check_study_ped2_validation import audit_study, now, read_json, verify_pins
from vad.data import read_jsonl
from vad.frame_data import window_start_indices
from vad.ped2_frame_data import Ped2FullFieldDataset
from vad.study_checkpoint import (
    aggregate_validation_windows, frozen_model_hash, instantiate_frozen_model,
    validate_frozen_checkpoint,
)
from vad.utils import (
    amp_dtype, autocast_context, file_hash, load_checkpoint, seed_everything,
    select_device, write_json,
)

MODEL_IDS = [f's{seed}-{arm}' for seed in (42, 43, 44) for arm in 'BD']
TEST_IDS = [f'Test{i:03}' for i in range(1, 13)]
SOURCE_FILES = (
    'scripts/evaluate_ped2_locked.py', 'vad/ped2_reference_adapter.py',
    'vad/ped2_metrics.py', 'scripts/bootstrap_fusion_study.py',
    'vad/ped2_frame_data.py', 'vad/ped2_references.py', 'vad/frame_data.py',
    'vad/frame_scoring.py', 'vad/study_checkpoint.py',
    'scripts/check_ped2_locked_validation.py', 'scripts/check_study_ped2_validation.py',
)


def put_json(path, value):
    """Exclusive finished artifacts; status.json is the only mutable output."""
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def put_jsonl(path, rows):
    with Path(path).open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + '\n')


def _fresh(path):
    if Path(path).is_symlink():
        raise FileExistsError('Use a fresh directory; output symbolic links are preserved.')
    path = Path(path).resolve()
    if path.exists() or path.is_symlink():
        raise FileExistsError('Use a fresh directory; existing evidence is preserved.')
    path.mkdir(parents=True, exist_ok=False)
    return path


def _add_pin(pins, path, digest=None):
    path = str(Path(path).resolve())
    current = file_hash(path)
    if digest is not None and digest != current:
        raise ValueError('A required artifact changed: ' + path)
    if path in pins and pins[path] != current:
        raise ValueError('Conflicting pinned artifact: ' + path)
    pins[path] = current


def _file_state(path):
    stat = Path(path).stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _stable_pin(pins, states, path):
    path = str(Path(path).resolve())
    before = _file_state(path)
    _add_pin(pins, path)
    if _file_state(path) != before:
        raise ValueError('A reference changed while it was hashed: ' + path)
    states[path] = before


def _verify_stable(pins, states):
    verify_pins(pins)
    if any(_file_state(path) != state for path, state in states.items()):
        raise ValueError('A reference file changed during locked scoring.')


def audit_preparation(manifest_path):
    """Verify the original 107 pins, 55 snapshots and completed normal GPU QA."""
    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    if (manifest.get('protocol_id') != 'ped2-strict-transfer-20261020'
            or manifest.get('purpose') != 'pretest_locked_protocol_and_normal_validation_only'
            or manifest.get('regression_checks_passed') != 230
            or manifest.get('target_values_opened') is not False
            or len(manifest.get('pins', {})) != 107
            or len(manifest.get('snapshot_sha256', {})) != 55):
        raise ValueError('Original pretest lock is incomplete or differs from preparation.')
    pins = {**manifest['pins'], **manifest['snapshot_sha256']}
    verify_pins(pins)
    _add_pin(pins, manifest_path)
    config, locked = audit_locked_config(manifest['configuration'], manifest['protocol'])
    pins.update(locked)
    models, source_pins = audit_study(config['source_study_manifest'], config['source_study_status'])
    if [m['model_id'] for m in models] != MODEL_IDS or len(manifest.get('models', [])) != 6:
        raise ValueError('The original six-model matrix is required.')
    for info, original in zip(models, manifest['models'], strict=True):
        if any(info.get(key) != value for key, value in original.items()):
            raise ValueError('A checkpoint identity differs from the pretest lock.')
        _add_pin(pins, info['checkpoint'], original['checkpoint_sha256'])
    pins.update(source_pins)
    normal = Path(manifest['normal_validation_output']).resolve()
    plan, report, status = (read_json(normal / name) for name in ('frozen_check_plan.json', 'report.json', 'status.json'))
    if (report.get('passed') is not True or report.get('device') != 'cuda:0'
            or report.get('models_checked') != 6 or report.get('validation_frames_per_model') != 480
            or report.get('all_pinned_files_unchanged') is not True
            or report.get('optimizer_created') is not False
            or status.get('status') != 'completed' or status.get('passed') is not True
            or status.get('completed_models') != MODEL_IDS
            or report.get('configuration_sha256') != file_hash(manifest['configuration'])
            or report.get('protocol_sha256') != file_hash(manifest['protocol'])
            or report.get('spatial_policy') != config['spatial']
            or any(report.get(k) is not False for k in ('test_inputs_inferred', 'test_annotation_values_read',
                                                      'test_reference_files_opened', 'training_performed',
                                                      'anomaly_metrics_computed', 'thresholds_calibrated'))):
        raise ValueError('Six-model full-field normal-only GPU QA did not pass.')
    if [m['model_id'] for m in plan.get('models', [])] != MODEL_IDS:
        raise ValueError('Normal-validation model matrix differs.')
    verify_pins(plan['pinned_files'])
    verify_pins(plan['validation_raw_frame_sha256'])
    for name in ('frozen_check_plan.json', 'report.json', 'status.json'):
        _add_pin(pins, normal / name)
    if [r.get('model_id') for r in report.get('model_results', [])] != MODEL_IDS:
        raise ValueError('Normal-validation reports omit a predeclared model.')
    for info, item in zip(models, report['model_results'], strict=True):
        if (item.get('passed') is not True or item.get('frames') != 480 or item.get('windows') != 58
                or item.get('checkpoint_and_model_unchanged') is not True
                or item.get('checkpoint_sha256') != info['checkpoint_sha256']
                or item.get('fusion_mask') != info['fusion_mask']
                or item.get('spatial_policy') != config['spatial']):
            raise ValueError('A model failed its completed normal-validation identity or coverage gate.')
        path = normal / (info['model_id'] + '.report.json')
        if read_json(path) != item:
            raise ValueError('Embedded and individual normal-validation reports differ.')
        _add_pin(pins, path)
        pred = Path(item['predictions_file']).resolve()
        if pred != normal / (info['model_id'] + '.predictions.jsonl'):
            raise ValueError('Unexpected normal-validation prediction path.')
        _add_pin(pins, pred, item['predictions_sha256'])
        rows = read_jsonl(pred)
        keys = [(r.get('sample_id'), r.get('frame_index')) for r in rows]
        expected = [(r['sample_id'], i) for r in read_jsonl(Path(config['package']) / 'inputs/val.jsonl')
                    for i in range(1, r['frame_count'] + 1)]
        if keys != expected or len(rows) != 480 or any(
                r.get('model_id') != info['model_id'] or type(r.get('windows_covering_frame')) is not int
                or r['windows_covering_frame'] < 1 or not all(
                    isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)
                    and math.isfinite(r[k]) and 0 <= r[k] <= 1 for k in ('anomaly_score', 'visual_only_score'))
                for r in rows):
            raise ValueError('Normal-validation native frame coverage is incomplete.')
    return manifest, config, models, pins


def audit_test_inputs(config):
    """Read only the prepared target-free test inputs and input hash registry."""
    package = Path(config['package']).resolve()
    registry = read_json(package / 'package_hashes.json')
    pins = {}
    _add_pin(pins, package / 'package_hashes.json')
    for name in ('protocol.json', 'inputs/test.jsonl', 'audit/input_frame_hashes.jsonl'):
        _add_pin(pins, package / name, registry.get(name))
    protocol = read_json(package / 'protocol.json')
    rows = read_jsonl(package / 'inputs/test.jsonl')
    if ([r.get('sample_id') for r in rows] != TEST_IDS
            or any(r.get('source_split') != 'test' for r in rows)
            or sum(r['frame_count'] for r in rows) != 2010
            or config['test']['clip_ids'] != TEST_IDS or config['test']['frames'] != 2010):
        raise ValueError('Require all twelve official target parents and 2010 native input frames.')
    dataset = Ped2FullFieldDataset(rows, {'frames': 16, 'size': 224}, 16, 8)
    expected, hashes = {}, {}
    source = Path(protocol['dataset_root']).resolve() / 'Test'
    for row in rows:
        for index, name in enumerate(row['frame_paths'], 1):
            path = Path(name).resolve()
            if path.parent != source / row['sample_id'] or path.suffix.lower() not in ('.tif', '.tiff'):
                raise ValueError('Target input pixels must come from their original official parent.')
            expected[str(path)] = (row['sample_id'], index)
    for entry in read_jsonl(package / 'audit/input_frame_hashes.jsonl'):
        if entry['sample_id'] not in TEST_IDS:
            continue
        path = str(Path(entry['path']).resolve())
        if (path not in expected or path in hashes or expected[path] != (entry['sample_id'], entry['frame_index'])
                or Path(path).stat().st_size != entry['bytes'] or file_hash(path) != entry['sha256']):
            raise ValueError('Prepared target input frame hashing or native indexing differs.')
        hashes[path] = entry['sha256']
    if set(hashes) != set(expected) or len(hashes) != 2010:
        raise ValueError('The original target input frame hash registry is incomplete.')
    return rows, dataset, pins, hashes


def verify_overlap_gate(path, config, input_manifest):
    gate = read_json(path)
    expected = {'purpose': 'ped2_source_target_overlap_readiness',
                'status': 'passed_for_locked_exploratory_transfer', 'test_launch_allowed': True,
                'independent_transfer_claim_allowed': False, 'test_targets_read': False,
                'unresolved_candidate_count': 0, 'source_videos': 1590, 'source_train_videos': 1272,
                'source_validation_videos': 318, 'target_clips': 28, 'target_frames': 4560,
                'source_container_hashes_current_verified_against_prior': 1590,
                'exact_file_matches': 0, 'exact_native_gray_sample_matches': 0,
                'pixel_verified_frame_pairs': 0, 'anomaly_masks_opened': False,
                'anomaly_intervals_opened': False, 'test_metrics_read_or_computed': False}
    if any(gate.get(k) != v or type(gate.get(k)) is not type(v) for k, v in expected.items()):
        raise ValueError('The explicit exploratory source-target overlap readiness gate did not pass.')
    gap = gate.get('max_source_requested_gap_seconds')
    if type(gap) not in (float, int) or not math.isfinite(gap) or not 0 <= gap <= 2 + 1e-9:
        raise ValueError('The full-source requested sampling grid exceeds its predeclared maximum gap.')
    artifacts = gate.get('artifact_sha256')
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError('Overlap readiness must preserve its source inventory and candidate artifact hashes.')
    verify_pins(artifacts)
    pins = gate.get('pins')
    if not isinstance(pins, dict) or not pins or str(Path(input_manifest).resolve()) not in pins:
        raise ValueError('Overlap readiness must pin these exact prepared target inputs.')
    source_path = Path(config['source_study_manifest']).resolve()
    source = read_json(source_path)
    split = Path(source['split_root']).resolve()
    required = (source_path, split / 'package_hashes.json', split / 'detection/train.jsonl', split / 'detection/val.jsonl')
    if any(str(p) not in pins for p in required):
        raise ValueError('Overlap readiness must bind the locked source study and training/validation membership.')
    if file_hash(split / 'package_hashes.json') != source['split_package_sha256']:
        raise ValueError('The source split registry differs from the locked training study.')
    split_registry = read_json(split / 'package_hashes.json')
    for name in ('detection/train.jsonl', 'detection/val.jsonl'):
        if file_hash(split / name) != split_registry.get(name):
            raise ValueError('Source membership differs from the fixed source split registry.')
    verify_pins(pins)
    result = {**pins, **artifacts}
    _add_pin(result, path)
    return gate, result


def aggregate_raw_windows(records, raw_rows, model_id):
    """Reproduce full native-frame means; reject altered windows or precision."""
    expected = []
    for record in records:
        for start in window_start_indices(record['frame_count'], 16, 8):
            end = min(start + 15, record['frame_count'])
            indices = list(range(start, end + 1))
            valid = [True] * len(indices) + [False] * (16 - len(indices))
            indices += [end] * (16 - len(indices))
            expected.append((record['sample_id'], start, end, indices, valid))
    if len(raw_rows) != len(expected):
        raise ValueError('Raw native-window coverage differs from the locked temporal policy.')
    windows = {row['sample_id']: [] for row in records}
    fields = {'model_id', 'sample_id', 'window_index', 'clip_start_frame', 'clip_end_frame',
              'original_frame_indices', 'valid_frame_mask', 'fused_probability', 'visual_probability'}
    for index, (row, target) in enumerate(zip(raw_rows, expected, strict=True)):
        if (set(row) != fields or row['model_id'] != model_id or type(row['window_index']) is not int
                or row['window_index'] != index
                or type(row['clip_start_frame']) is not int or type(row['clip_end_frame']) is not int
                or (row['sample_id'], row['clip_start_frame'], row['clip_end_frame'],
                    row['original_frame_indices'], row['valid_frame_mask']) != target
                or any(type(i) is not int for i in row['original_frame_indices'])
                or any(type(v) is not bool for v in row['valid_frame_mask'])):
            raise ValueError('Raw predictions differ from original native window identities.')
        for name in ('fused_probability', 'visual_probability'):
            value = row[name]
            if (type(value) is not float or not math.isfinite(value) or not 0 <= value <= 1
                    or float(torch.tensor(value, dtype=torch.float32)) != value):
                raise ValueError('Raw window scores must be exact finite float32 probabilities.')
        windows[row['sample_id']].append({
            'indices': torch.tensor(row['original_frame_indices'], dtype=torch.int64),
            'valid': torch.tensor(row['valid_frame_mask'], dtype=torch.bool),
            'fused': row['fused_probability'], 'visual': row['visual_probability'],
        })
    frames, coverage = aggregate_validation_windows(records, windows)
    return [{'model_id': model_id, **row} for row in frames], coverage


@torch.no_grad()
def infer_windows(model, loader, records, model_id, device, dtype):
    raw = []
    for batch in loader:
        video = batch['video'].to(device, non_blocking=True)
        with autocast_context(device, dtype):
            result = model.detection(model.encode(video), video)
        fused = result['fused_logits'].float().sigmoid().cpu()
        visual = result['visual_logits'].float().sigmoid().cpu()
        if fused.shape != (len(batch['sample_id']),) or visual.shape != fused.shape:
            raise ValueError('Invalid scalar window logits.')
        for i, sample in enumerate(batch['sample_id']):
            raw.append({'model_id': model_id, 'sample_id': sample, 'window_index': len(raw),
                        'clip_start_frame': int(batch['clip_start_frame'][i]),
                        'clip_end_frame': int(batch['clip_end_frame'][i]),
                        'original_frame_indices': batch['original_frame_indices'][i].tolist(),
                        'valid_frame_mask': batch['valid_frame_mask'][i].tolist(),
                        'fused_probability': float(fused[i]), 'visual_probability': float(visual[i])})
    frames, coverage = aggregate_raw_windows(records, raw, model_id)
    return raw, frames, coverage


def _snapshot(pins, output):
    snapshots = {}
    for name, digest in pins.items():
        source = Path(name)
        if source.suffix not in ('.py', '.json', '.jsonl', '.txt', '.yaml', '.yml'):
            continue
        if not source.is_relative_to(ROOT):
            continue
        target = output / 'source_snapshot' / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if file_hash(target) != digest:
            raise ValueError('Snapshot changed while copying: ' + name)
        snapshots[str(target)] = digest
    return snapshots


def run_inference(args):
    started = time.monotonic()
    manifest, config, models, pins = audit_preparation(args.manifest)
    rows, dataset, package_pins, frame_hashes = audit_test_inputs(config)
    pins.update(package_pins)
    gate, gate_pins = verify_overlap_gate(args.overlap_audit, config, Path(config['package']) / 'inputs/test.jsonl')
    pins.update(gate_pins)
    if not Path(args.implementation_protocol).read_text().strip():
        raise ValueError('Require a nonempty pre-inference implementation and limited-claim protocol.')
    _add_pin(pins, args.implementation_protocol)
    if args.execution_config is not None:
        _add_pin(pins, args.execution_config)
    for name in SOURCE_FILES:
        _add_pin(pins, ROOT / name)
    for path in sorted((ROOT / 'tests').glob('test_ped2*.py')):
        _add_pin(pins, path)
    verify_pins(pins)
    output = _fresh(args.output_directory)
    reports = []
    try:
        snapshots = _snapshot(pins, output)
        public_models = [{k: v for k, v in m.items() if k not in ('config', 'provenance', 'tokenizer')} for m in models]
        plan = {'format_version': 1, 'purpose': 'locked_exploratory_ped2_test_inference',
                'created_utc': now(), 'configuration': config, 'models': public_models,
                'original_preparation_manifest': str(Path(args.manifest).resolve()),
                'overlap_audit': str(Path(args.overlap_audit).resolve()),
                'implementation_protocol': str(Path(args.implementation_protocol).resolve()),
                'pinned_files': pins, 'snapshot_sha256': snapshots, 'test_input_sha256': frame_hashes,
                'input_records': rows, 'native_frames': 2010, 'native_windows': len(dataset),
                'independent_transfer_claim_allowed': False, 'test_targets_read': False,
                'training_performed': False, 'optimizer_created': False,
                'score_normalization_performed': False, 'threshold_fitting_performed': False}
        put_json(output / 'frozen_inference_plan.json', plan)
        write_json(output / 'status.json', {'status': 'running', 'started_utc': now(), 'completed_models': []})
        device = select_device('cuda')
        if device.type != 'cuda':
            raise RuntimeError('The locked protocol requires CUDA inference.')
        for info in models:
            verify_pins(pins)
            seed_everything(info['seed'])
            checkpoint = load_checkpoint(info['checkpoint'])
            validate_frozen_checkpoint(checkpoint, info['config'], seed=info['seed'], variant=info['variant'],
                provenance=info['provenance'], parent_sha256=info['parent_checkpoint_sha256'],
                split_sha256=info['source_split_package_sha256'], tokenizer=info['tokenizer'])
            model = instantiate_frozen_model(checkpoint, device)
            del checkpoint
            if model.fusion_mask != info['fusion_mask']:
                raise ValueError('Frozen source model fusion mask differs.')
            before = frozen_model_hash(model)
            dtype = amp_dtype(device, info['config']['training'].get('precision', 'auto'))
            loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=2, pin_memory=True, prefetch_factor=2)
            begin = time.monotonic()
            torch.cuda.reset_peak_memory_stats(device)
            raw, frames, coverage = infer_windows(model, loader, rows, info['model_id'], device, dtype)
            if len(frames) != 2010 or frozen_model_hash(model) != before:
                raise RuntimeError('Incomplete target frame coverage or model state mutation.')
            verify_pins(pins)
            raw_path = output / (info['model_id'] + '.windows.jsonl')
            prediction_path = output / (info['model_id'] + '.predictions.jsonl')
            put_jsonl(raw_path, raw)
            put_jsonl(prediction_path, frames)
            replay, replay_coverage = aggregate_raw_windows(rows, read_jsonl(raw_path), info['model_id'])
            if replay != read_jsonl(prediction_path) or replay_coverage != coverage:
                raise RuntimeError('Saved raw-window replay differs from saved frame probabilities.')
            report = {'model_id': info['model_id'], 'seed': info['seed'], 'variant': info['variant'],
                'passed': True, 'fusion_mask': info['fusion_mask'], 'checkpoint': info['checkpoint'],
                'checkpoint_sha256': info['checkpoint_sha256'], 'model_state_sha256_before_and_after': before,
                'checkpoint_and_model_unchanged': True, 'frames': len(frames), 'windows': len(raw),
                'coverage': coverage, 'source_autocast_dtype': str(dtype), 'raw_probability_dtype': 'float32',
                'frame_overlap_accumulation_dtype': 'float64', 'raw_window_replay_exact': True,
                'raw_windows_file': str(raw_path), 'raw_windows_sha256': file_hash(raw_path),
                'predictions_file': str(prediction_path), 'predictions_sha256': file_hash(prediction_path),
                'elapsed_seconds': time.monotonic() - begin,
                'peak_allocated_gpu_bytes': torch.cuda.max_memory_allocated(device), 'test_targets_read': False}
            report_path = output / (info['model_id'] + '.report.json')
            put_json(report_path, report)
            reports.append({'report_file': str(report_path), 'report_sha256': file_hash(report_path), **report})
            write_json(output / 'status.json', {'status': 'running', 'completed_models': [r['model_id'] for r in reports]})
            print(json.dumps({'completed_model': info['model_id'], 'frames': len(frames), 'windows': len(raw)}), flush=True)
            del model, loader
            gc.collect()
            torch.cuda.empty_cache()
        verify_pins(pins)
        verify_pins(frame_hashes)
        verify_pins(snapshots)
        registry = {'format_version': 1, 'purpose': 'all_six_ped2_test_predictions_locked_before_target_read',
            'completed_utc': now(), 'model_ids': MODEL_IDS, 'model_results': reports,
            'inference_plan': str(output / 'frozen_inference_plan.json'),
            'inference_plan_sha256': file_hash(output / 'frozen_inference_plan.json'),
            'original_frames_per_model': 2010, 'native_windows_per_model': len(dataset),
            'test_targets_read': False, 'anomaly_metrics_computed': False,
            'independent_transfer_claim_allowed': False, 'all_sources_inputs_models_unchanged': True,
            'elapsed_seconds': time.monotonic() - started}
        registry_path = output / 'prediction_registry.json'
        put_json(registry_path, registry)
        put_json(output / 'prediction_registry.sha256.json', {str(registry_path): file_hash(registry_path)})
        write_json(output / 'status.json', {'status': 'completed', 'completed_models': MODEL_IDS,
            'finished_utc': now(), 'test_targets_read': False, 'prediction_registry_sha256': file_hash(registry_path)})
        return registry
    except Exception as error:
        write_json(output / 'status.json', {'status': 'failed', 'error': f'{type(error).__name__}: {error}',
            'completed_models': [r['model_id'] for r in reports], 'finished_utc': now(), 'test_targets_read': False})
        raise


def load_locked_predictions(inference_directory):
    """Validate all models, checkpoints, source pins and raw replay before targets."""
    directory = Path(inference_directory).resolve()
    registry_path = directory / 'prediction_registry.json'
    sidecar = read_json(directory / 'prediction_registry.sha256.json')
    if sidecar != {str(registry_path): file_hash(registry_path)}:
        raise ValueError('Immutable prediction registry digest differs.')
    registry, status = read_json(registry_path), read_json(directory / 'status.json')
    if (registry.get('purpose') != 'all_six_ped2_test_predictions_locked_before_target_read'
            or registry.get('model_ids') != MODEL_IDS or registry.get('original_frames_per_model') != 2010
            or registry.get('test_targets_read') is not False or registry.get('anomaly_metrics_computed') is not False
            or registry.get('all_sources_inputs_models_unchanged') is not True
            or status.get('status') != 'completed' or status.get('completed_models') != MODEL_IDS
            or status.get('prediction_registry_sha256') != file_hash(registry_path)):
        raise ValueError('All six target-free predictions must be completed and locked before scoring.')
    plan_path = Path(registry['inference_plan']).resolve()
    if plan_path != directory / 'frozen_inference_plan.json' or file_hash(plan_path) != registry['inference_plan_sha256']:
        raise ValueError('Inference plan changed.')
    plan = read_json(plan_path)
    verify_pins(plan['pinned_files'])
    verify_pins(plan['snapshot_sha256'])
    verify_pins(plan['test_input_sha256'])
    _, config, models, _ = audit_preparation(plan['original_preparation_manifest'])
    rows, dataset, _, _ = audit_test_inputs(config)
    if plan['configuration'] != config or plan['input_records'] != rows or plan['native_windows'] != len(dataset):
        raise ValueError('Inference input configuration or native membership changed.')
    verify_overlap_gate(plan['overlap_audit'], config, Path(config['package']) / 'inputs/test.jsonl')
    if [m['model_id'] for m in registry['model_results']] != MODEL_IDS:
        raise ValueError('Prediction registry model matrix differs.')
    predictions, artifact_pins = {}, {str(registry_path): file_hash(registry_path), str(plan_path): file_hash(plan_path)}
    for model, item in zip(models, registry['model_results'], strict=True):
        if (item.get('checkpoint_sha256') != model['checkpoint_sha256']
                or item.get('fusion_mask') != model['fusion_mask'] or item.get('passed') is not True
                or item.get('frames') != 2010 or item.get('windows') != len(dataset)
                or item.get('test_targets_read') is not False):
            raise ValueError('Archived official prediction model identity differs.')
        for name, digest in (('report_file', 'report_sha256'), ('raw_windows_file', 'raw_windows_sha256'),
                             ('predictions_file', 'predictions_sha256')):
            path = Path(item[name]).resolve()
            if path.parent != directory:
                raise ValueError('Prediction artifacts must belong to this locked inference directory.')
            _add_pin(artifact_pins, path, item[digest])
        embedded = {k: v for k, v in item.items() if k not in ('report_file', 'report_sha256')}
        if read_json(item['report_file']) != embedded:
            raise ValueError('Embedded and individual prediction report differ.')
        replay, coverage = aggregate_raw_windows(rows, read_jsonl(item['raw_windows_file']), model['model_id'])
        archived = read_jsonl(item['predictions_file'])
        if replay != archived or coverage != item['coverage']:
            raise ValueError('Raw-window/native-frame exact replay failed before target opening.')
        predictions[model['model_id']] = archived
    return registry, plan, rows, predictions, artifact_pins


def run_scoring(args):
    started = time.monotonic()
    registry, plan, rows, predictions, artifact_pins = load_locked_predictions(args.inference_directory)
    config = plan['configuration']
    package = Path(config['package'])
    reference_mapping = package / 'references/test_mapping.jsonl'
    package_registry = read_json(package / 'package_hashes.json')
    _add_pin(artifact_pins, reference_mapping, package_registry.get('references/test_mapping.jsonl'))
    output = _fresh(args.output_directory)
    opened = False
    metrics_started = False
    metrics_completed = False
    try:
        # Explicit evaluation-only imports occur after the immutable six-model
        # prediction registry and every saved raw overlap mean have been checked.
        from vad.ped2_reference_adapter import load_evaluation_references
        from vad.ped2_references import validate_reference_mapping
        reference_rows = read_jsonl(reference_mapping)
        checked = validate_reference_mapping(rows, reference_rows)
        reference_pins, reference_states = {}, {}
        for row in checked:
            _stable_pin(reference_pins, reference_states, row['annotation_file'])
            for path in row['mask_paths']:
                _stable_pin(reference_pins, reference_states, path)
        original_annotation = read_json(package / 'protocol.json')['test_annotation_sha256']
        if len({r['annotation_file'] for r in checked}) != 1 or any(
                reference_pins[str(r['annotation_file'])] != original_annotation for r in checked):
            raise ValueError('Publisher annotation file differs from the original prepared hash.')
        evaluation_lock = {'purpose': 'ped2_scoring_lock_before_reference_values', 'created_utc': now(),
            'prediction_registry_sha256': file_hash(Path(args.inference_directory) / 'prediction_registry.json'),
            'prediction_artifact_pins': artifact_pins, 'reference_file_pins': reference_pins,
            'reference_file_stat_before_read': reference_states,
            'source_input_implementation_pins': plan['pinned_files'], 'test_targets_read_at_lock': False,
            'references': config['references'], 'evaluation': config['evaluation'], 'uncertainty': config['uncertainty'],
            'independent_transfer_claim_allowed': False}
        put_json(output / 'evaluation_lock.json', evaluation_lock)
        _add_pin(artifact_pins, output / 'evaluation_lock.json')
        write_json(output / 'status.json', {'status': 'checking_all_references_before_metrics', 'test_targets_read': False,
            'anomaly_metrics_computed': False, 'started_utc': now()})
        verify_pins(artifact_pins)
        _verify_stable(reference_pins, reference_states)
        verify_pins(plan['pinned_files'])
        opened = True
        references = load_evaluation_references(rows, reference_rows, include_pixel_masks=False)
        # No metric module is imported or called until ALL 2010 native masks,
        # geometry, binary encodings and publisher interval labels agree.
        _verify_stable(reference_pins, reference_states)
        reference_audit = {'passed': True, 'all_reference_gates_passed': True,
            'native_frames': sum(len(r.frame_targets) for r in references.values()),
            'parents': len(references), 'mask_geometry_binary_and_interval_agreement_exact': True,
            'test_targets_read': True, 'anomaly_metrics_computed': False,
            'reference_files_unchanged': True, 'evaluation_lock_sha256': file_hash(output / 'evaluation_lock.json')}
        put_json(output / 'reference_integrity.json', reference_audit)
        _add_pin(artifact_pins, output / 'reference_integrity.json')
        if reference_audit['native_frames'] != 2010 or reference_audit['parents'] != 12:
            raise ValueError('Reference reader returned incomplete official target membership.')
        from vad.ped2_metrics import evaluate_paired_models
        metrics_started = True
        result = evaluate_paired_models(rows, predictions,
            {k: v.frame_targets for k, v in references.items()},
            bootstrap_replicates=10000, bootstrap_seed=20261020)
        metrics_completed = True
        verify_pins(artifact_pins)
        _verify_stable(reference_pins, reference_states)
        verify_pins(plan['pinned_files'])
        result.update(completed_utc=now(), status='completed',
            experiment='locked_exploratory_source_transfer_not_independent_footage_proof',
            independent_transfer_claim_allowed=False, reference_integrity=reference_audit,
            prediction_registry_sha256=evaluation_lock['prediction_registry_sha256'],
            evaluation_lock_sha256=file_hash(output / 'evaluation_lock.json'),
            reference_integrity_sha256=file_hash(output / 'reference_integrity.json'),
            all_sources_inputs_checkpoints_predictions_references_unchanged=True,
            elapsed_seconds=time.monotonic() - started)
        put_json(output / 'results.json', result)
        write_json(output / 'status.json', {'status': 'completed', 'test_targets_read': True,
            'anomaly_metrics_computed': True, 'finished_utc': now(), 'results_sha256': file_hash(output / 'results.json')})
        return result
    except Exception as error:
        write_json(output / 'status.json', {'status': 'failed', 'error': f'{type(error).__name__}: {error}',
            'test_targets_read': opened, 'anomaly_metrics_started': metrics_started,
            'anomaly_metrics_completed': metrics_completed,
            'anomaly_metrics_computed': metrics_started, 'finished_utc': now()})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    infer = sub.add_parser('infer', help='Archive all six fixed models before any target reads.')
    infer.add_argument('--manifest', type=Path, default=ROOT / 'studies/ped2-strict-transfer-20261020/manifest.json')
    infer.add_argument('--overlap-audit', type=Path, required=True)
    infer.add_argument('--implementation-protocol', type=Path, required=True)
    infer.add_argument('--execution-config', type=Path)
    infer.add_argument('--output-directory', type=Path, required=True)
    score = sub.add_parser('score', help='Verify locked predictions, unseal every reference, then score.')
    score.add_argument('--inference-directory', type=Path, required=True)
    score.add_argument('--output-directory', type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_inference(args) if args.mode == 'infer' else run_scoring(args)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
