#!/usr/bin/env python3
"""Independent post-score dense UCF reproduction, without production metrics.

Only the CLI reads real values, after authenticating the complete twelve-model
seal, CPU prediction audit and scoring lock. This module imports no scorer,
reference reader, dense adapter, GPU library or production metric helper.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODELS = tuple(f's{s}-{a}' for s in (42, 43, 44) for a in 'ABCD')
VIEWS = ('official_290', 'canonical_289')
ENDPOINTS = ('frame_roc_auc', 'frame_average_precision')
CONTRASTS = {'D_minus_B': ('D', 'B'), 'C_minus_A': ('C', 'A'),
             'B_minus_A': ('B', 'A'), 'D_minus_C': ('D', 'C')}
REFERENCE_SHA = '3b9542413f2ed9e94f73bf0488c151b3d7d595a8d2ad30f524e9243a2ae2a17c'
ADJUSTMENTS_SHA = '5f582d56561a6cf9ade29ffb63cc4ca6fc95d1fcc0f90b7f76d3e3de524c8e8e'
CATEGORIES = {'Abuse', 'Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion', 'Fighting',
              'RoadAccidents', 'Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism', 'Normal'}
ARCHIVE_KEYS = {'fused_logits', 'visual_logits', 'reconstruction_error', 'probabilities',
                'native_frame_scores', 'native_votes'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read(path):
    def invalid(value):
        raise ValueError('Nonfinite JSON literal: ' + value)
    return json.loads(Path(path).read_text(), object_pairs_hook=_pairs, parse_constant=invalid)


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def match(record, expected, message):
    require(isinstance(record, dict), message)
    for key, value in expected.items():
        require(record.get(key) == value and (type(value) not in (bool, int)
                or type(record.get(key)) is type(value)), message + ': ' + key)


def close(actual, expected, message):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), message + ': shape/finite')
    error = float(np.max(np.abs(a - b))) if a.size else 0.
    require(error <= 1e-12, message + ': numerical difference ' + str(error))
    return error


def timestamp(value):
    require(isinstance(value, str), 'Chronology must be a string.')
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None, 'Chronology must be timezone-aware.')
    return result


def chronology(sequence):
    times = [timestamp(value) for value in sequence]
    require(times == sorted(times), 'Seal/audit/reference/metric chronology differs.')
    return True


def parse_intervals(text, filename_counts):
    """Own six-column parser; literal 1-based inclusive support intersection.

    Returns full native uint8 arrays keyed by filename, and explicit raw/effective
    changes in publisher line/event order. Zero is an out-of-support endpoint,
    never evidence for changing the index convention.
    """
    require(isinstance(text, str) and text.strip() and '\x00' not in text and '\ufeff' not in text,
            'Plain nonempty UTF-8 annotation text required.')
    require(isinstance(filename_counts, dict) and filename_counts and all(
        isinstance(name, str) and type(n) is int and n > 0 for name, n in filename_counts.items()),
        'Unique filenames and positive integer native counts required.')
    labels, changes = {}, []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        require(len(fields) == 6 and all(re.fullmatch(r'-?[0-9]+', x) for x in fields[2:]),
                'Exactly six columns/four literal integers required.')
        name, category = fields[:2]
        pattern = (r'Normal_Videos_[0-9]+_x264[.]mp4' if category == 'Normal'
                   else re.escape(category) + r'[0-9]+_x264[.]mp4')
        require(category in CATEGORIES and re.fullmatch(pattern, name) and Path(name).name == name,
                'Category/basename mismatch.')
        require(name in filename_counts and name not in labels, 'Unexpected or duplicate reference filename.')
        values = list(map(int, fields[2:])); pairs = [values[:2], values[2:]]
        target = np.zeros(filename_counts[name], dtype=np.uint8)
        absent, active = False, 0
        for event_index, (start, end) in enumerate(pairs, 1):
            if (start, end) == (-1, -1):
                absent = True
                continue
            require(not absent and start >= 0 and end >= start, 'Invalid sentinel, order or endpoint.')
            active += 1
            lo, hi = max(1, start), min(filename_counts[name], end)
            effective = [lo, hi] if lo <= hi else None
            if effective != [start, end]:
                changes.append({'video_filename': name, 'source_line_number': line_number,
                    'event_index': event_index, 'decoded_frames': filename_counts[name],
                    'raw': [start, end], 'effective': effective,
                    'reason': 'explicit_author_policy_intersection_with_decoded_1_to_N'})
            if effective is not None:
                target[lo - 1:hi] = 1
        require((category == 'Normal') == (active == 0), 'Category/event presence mismatch.')
        labels[name] = target
    require(set(labels) == set(filename_counts), 'Complete exact annotation membership required.')
    return labels, changes


def component_layout(ids, unique, content_groups, labels):
    require(len(set(ids)) == len(ids) and len(set(unique)) == len(unique)
            and set(unique) <= set(ids) and set(content_groups) == set(ids) == set(labels),
            'Exact unique official/reference/component membership required.')
    clusters = list(dict.fromkeys(content_groups[sid] for sid in ids))
    require(all(isinstance(x, str) and x for x in clusters)
            and len(unique) == len(clusters) == len({content_groups[sid] for sid in unique}),
            'Canonical view must retain exactly one member per component.')
    bygroup = {}; y, g, mask = [], [], []
    for sid in ids:
        label = labels[sid]
        require(isinstance(label, np.ndarray) and label.ndim == 1 and len(label) > 0
                and label.dtype.kind in 'biu' and np.isin(label, (0, 1)).all(), 'Full native binary labels required.')
        group = content_groups[sid]
        if group in bygroup:
            require(np.array_equal(bygroup[group], label), 'Exact-content aliases disagree on native labels.')
        bygroup[group] = label
        y.append(label); g.append(np.full(len(label), clusters.index(group), np.int32))
        mask.append(np.full(len(label), sid in unique, np.bool_))
    strata = np.array([int(bygroup[c].any()) for c in clusters], np.uint8)
    require(set(strata.tolist()) == {0, 1}, 'Both parent-video class strata required.')
    return np.concatenate(y), np.concatenate(g), np.concatenate(mask), clusters, strata


def independent_draws(strata, replicates=10000, seed=20261023):
    strata = np.asarray(strata)
    require(strata.ndim == 1 and strata.dtype.kind in 'biu' and set(strata.tolist()) == {0, 1}
            and type(replicates) is int and replicates >= 2 and type(seed) is int and seed >= 0,
            'Integer two-stratum draw contract required.')
    rng = np.random.Generator(np.random.PCG64(seed))
    result = np.zeros((replicates, len(strata)), np.int64)
    for label in (0, 1):
        positions = np.flatnonzero(strata == label)
        result[:, positions] = rng.multinomial(len(positions), np.repeat(1/len(positions), len(positions)),
                                             size=replicates)
    return result


def sparse_tie_metrics(y, scores, groups, weights, chunk_size=8):
    """Independent sparse exact-score counts and trapezoidal ROC/stepwise PR.

    Only draws×score-ties arrays exist; never draws×native-frame weights. Exact
    floating values are grouped with numpy.unique, with no bins or rank rounding.
    """
    y, scores, groups, weights = map(np.asarray, (y, scores, groups, weights))
    require(y.ndim == 1 and len(y) > 0 and y.dtype.kind in 'biu' and np.isin(y, (0, 1)).all()
            and scores.shape == y.shape and scores.dtype == np.float64 and np.isfinite(scores).all()
            and np.all((scores >= 0) & (scores <= 1)) and groups.shape == y.shape
            and groups.dtype.kind in 'iu' and weights.ndim == 2 and weights.dtype.kind in 'iu'
            and len(weights) > 0 and np.all(weights >= 0) and groups.min() >= 0
            and groups.max() < weights.shape[1] and type(chunk_size) is int and chunk_size > 0,
            'Aligned binary targets/F64 probabilities/integer whole-component weights required.')
    require(int(weights.max()) * len(y) < np.iinfo(np.int64).max, 'Weighted counts may overflow.')
    unique_scores, ascending = np.unique(scores, return_inverse=True)
    tie = len(unique_scores) - 1 - ascending
    matrices = []
    for label in (1, 0):
        selected = y == label
        matrices.append(sparse.coo_matrix((np.ones(int(selected.sum()), np.int64),
            (tie[selected], groups[selected])), shape=(len(unique_scores), weights.shape[1])).tocsr())
    result = np.empty((2, len(weights)), np.float64)
    for begin in range(0, len(weights), chunk_size):
        end = min(begin + chunk_size, len(weights))
        positive, negative = [(matrix @ weights[begin:end].T).T.copy() for matrix in matrices]
        tp, fp = np.cumsum(positive, axis=1, dtype=np.int64), np.cumsum(negative, axis=1, dtype=np.int64)
        p, n = tp[:, -1:], fp[:, -1:]
        require(np.all(p > 0) and np.all(n > 0), 'Every draw must retain both frame classes; no retry.')
        tpr = tp/p
        # Equivalent to integrating the tied-score ROC trapezoids from (0,0).
        result[0, begin:end] = np.sum((negative/n)*(tpr - positive/(2*p)), axis=1)
        precision = np.divide(tp, tp+fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp+fp) != 0)
        result[1, begin:end] = np.sum((positive/p)*precision, axis=1)
    return result, {'distinct_exact_scores': len(unique_scores),
        'positive_nonzero_tie_component_cells': matrices[0].nnz,
        'negative_nonzero_tie_component_cells': matrices[1].nnz}


def native_scores(archive, prepared, n, w):
    require(set(archive) == ARCHIVE_KEYS, 'Unexpected prediction archive fields.')
    for key in ARCHIVE_KEYS - {'native_frame_scores', 'native_votes'}:
        a = archive[key]
        require(a.dtype == np.float32 and a.shape == (w,) and np.isfinite(a).all(), 'Raw F32 stream coverage differs.')
    p = archive['probabilities']
    require(np.all((p >= 0) & (p <= 1)) and np.all(archive['reconstruction_error'] >= 0), 'Raw probability/error range differs.')
    require(np.max(np.abs(expit(archive['fused_logits']).astype(np.float64)-p)) <= 2.4e-7,
            'Raw sigmoid differs from saved F32 probability.')
    score, votes = archive['native_frame_scores'], archive['native_votes']
    require(score.dtype == np.float64 and score.shape == (n,) and np.isfinite(score).all()
            and np.all((score >= 0) & (score <= 1)) and votes.dtype == np.int32 and votes.shape == (n,),
            'Native F64 score/I32 vote schema differs.')
    require(np.array_equal(prepared['native_ordinal0'], np.arange(n, dtype=np.int64)), 'Native ordinals differ.')
    left, right = prepared['native_support_start0'], prepared['native_support_stop0']
    require(left.dtype == right.dtype == np.int64 and left.shape == right.shape == (w,), 'Native window supports differ.')
    total = np.zeros(n, np.float64); count = np.zeros(n, np.int32)
    for start, stop, probability in zip(left, right, p, strict=True):
        require(0 <= start < stop <= n, 'Invalid native support intersection.')
        total[start:stop] += float(probability); count[start:stop] += 1
    require(np.all(count > 0) and np.array_equal(count, votes)
            and np.array_equal(count, prepared['native_support_votes']), 'Native coverage/vote mismatch.')
    require(np.array_equal(score.view(np.uint64), (total/count).view(np.uint64)), 'Native score replay is not bitexact F64.')
    return score


def summary_check(item, point_values, draws):
    require(isinstance(item, dict), 'Missing summary.')
    error = close(item['values_in_seed_order'], point_values, 'Seed order')
    error = max(error, close([item['equal_weight_mean'], item['sample_SD_across_source_seeds']],
        [np.mean(point_values), np.std(point_values, ddof=1)], 'Seed mean/sample SD'))
    interval = np.quantile(draws, [.025, .975], method='linear')
    error = max(error, close(item['conditional_95_percentile_interval'], interval, 'Linear percentile interval'))
    require(type(item['interval_includes_zero']) is bool
            and item['interval_includes_zero'] == bool(interval[0] <= 0 <= interval[1]), 'Interval interpretation differs.')
    return error


def run(args):
    started, start_time = now(), time.monotonic()
    output = Path(args.output_directory).resolve()
    require(not output.exists() and not output.is_symlink(), 'Audit output must be a new directory.')
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {}; labels_opened = False; metric_started = False
    def pin(path, expected=None):
        path = Path(path)
        require(path.is_absolute() and not path.is_symlink() and path.resolve() == path and path.is_file(), 'Unaliased absolute artifact required: ' + str(path))
        actual = sha(path)
        require(expected is None or actual == expected, 'Artifact SHA mismatch: ' + str(path))
        require(str(path) not in artifacts or artifacts[str(path)] == actual, 'Conflicting artifact pin.')
        artifacts[str(path)] = actual
        return path
    def npz(path, expected=None):
        with np.load(pin(path, expected), allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    write(output/'audit_plan.json', {'schema': 'ucf_dense_results_audit_v1', 'started_utc': started,
        'purpose': 'independent_ucf_dense_final_results_reproduction', 'script_path': str(Path(__file__).resolve()),
        'script_sha256': sha(__file__), 'actual_reference_values_accessed': False, 'GPU_used': False})
    try:
        if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
        from vad.ucf_dense_execution_20261023 import read_dense_execution
        manifest_path = pin(Path(args.execution_manifest).resolve())
        manifest, source, protocol = read_dense_execution(manifest_path)
        require(str(Path(__file__).resolve()) in manifest['execution_sources'], 'Final auditor lacks prospective code pin.')
        for path, h in manifest['evidence_sha256'].items(): pin(path, h)
        match(manifest, {'training_allowed': False, 'test_history_disclosed': True, 'fresh_confirmation_claim': False}, 'Execution scope changed')
        parents = [p for p in protocol['parents'] if p['split'] == 'test']
        ids = [p['sample_id'] for p in parents]
        require(len(ids) == len(set(ids)) == 290 and sum(p['native_frames'] for p in parents) == 1111808
                and sum(p['windows'] for p in parents) == 36898, 'Fixed native input census differs.')
        views = protocol['test_content_views']; unique = views['canonical_test_sample_ids']; content = views['content_groups']
        require(ids == views['official_test_sample_ids'] and content == source['content_groups'] and len(unique) == 289, 'Fixed 290/289 views differ.')
        source_path = pin(source['input_paths']['test'])
        inputs = [json.loads(line) for line in source_path.read_text().splitlines() if line.strip()]
        require([r['sample_id'] for r in inputs] == ids and all(
            r['video_path'] == p['video_path'] and r['decoded_frames'] == p['native_frames']
            for r, p in zip(inputs, parents, strict=True)), 'Original full native membership differs.')
        registry_path = pin(Path(args.prediction_registry).resolve()); registry = read(registry_path)
        audit_path = pin(Path(args.prediction_audit).resolve()); audit = read(audit_path)
        resultdir = Path(args.results_directory).resolve()
        resultpath = pin(resultdir/'results.json'); result = read(resultpath)
        status = read(pin(resultdir/'status.json'))
        match(status, {'status': 'completed', 'actual_reference_values_accessed': True, 'anomaly_metrics_computed': True,
            'results_sha256': artifacts[str(resultpath)]}, 'Scoring did not complete')
        match(result, {'schema': 'ucf_dense_fixed12_results_v1', 'status': 'completed',
            'execution_manifest_sha256': artifacts[str(manifest_path)], 'prediction_registry_sha256': artifacts[str(registry_path)],
            'prediction_audit_sha256': artifacts[str(audit_path)], 'all_twelve_streams_and_independent_replay_before_label_arrays': True,
            'both_views_reported': True, 'new_training_performed': False, 'test_thresholds_fitted': False,
            'historically_pristine_test_claim': False, 'population_caption_benefit_claim': False}, 'Result receipt differs')
        match(registry, {'status': 'completed', 'passed': True, 'model_count': 12, 'parents_per_model': 290,
            'parent_predictions': 3480, 'test_windows': 442776, 'actual_reference_values_accessed': False,
            'training_performed': False, 'anomaly_metrics_computed': False,
            'execution_manifest_sha256': artifacts[str(manifest_path)]}, 'Incomplete prediction seal')
        match(audit, {'schema': 'ucf_dense_prediction_audit_v1', 'status': 'completed', 'passed': True,
            'prediction_registry_sha256': artifacts[str(registry_path)], 'execution_manifest_sha256': artifacts[str(manifest_path)],
            'model_count': 12, 'parents_per_model': 290, 'native_frames_per_model': 1111808, 'windows_per_model': 36898,
            'complete_archive_replay': True, 'actual_reference_values_accessed': False,
            'GPU_used': False, 'model_inference_performed': False}, 'Independent prediction receipt differs')
        for path, h in audit['artifact_sha256'].items(): pin(path, h)
        lock = read(pin(resultdir/'evaluation_lock.json', result['evaluation_lock_sha256']))
        match(lock, {'schema': 'ucf_dense_scoring_lock_v1', 'execution_manifest_sha256': artifacts[str(manifest_path)],
            'prediction_registry_sha256': artifacts[str(registry_path)], 'prediction_audit_sha256': artifacts[str(audit_path)],
            'all_twelve_complete_streams_and_independent_replay_authenticated': True,
            'reference_values_read_in_this_scoring_run': False, 'anomaly_metrics_computed': False}, 'Pre-reference scoring authentication differs')
        for path, h in lock['artifact_sha256'].items(): pin(path, h)
        integrity = read(pin(resultdir/'reference_integrity.json', result['reference_integrity_sha256']))
        match(integrity, {'passed': True, 'parents': 290, 'native_frames': 1111808, 'normal_components': 149,
            'anomalous_components': 140, 'actual_full_native_label_arrays_constructed': True,
            'reference_values_parsed_once_after_full_seal_and_audit': True}, 'Reference receipt differs')
        gate = read(pin(registry['validation_witness_gate_path'], registry['validation_witness_gate_sha256']))
        plan = read(pin(registry['inference_plan_path'], registry['inference_plan_sha256']))
        chronology([manifest['created_utc'], registry['started_utc'], plan['created_utc'], gate['completed_utc'],
            registry['test_forward_started_utc'], registry['completed_utc'], audit['started_utc'], audit['completed_utc'],
            lock['created_utc'], integrity['created_utc'], result['completed_utc'], started])
        require(timestamp(gate['completed_utc']) < timestamp(registry['test_forward_started_utc']), 'Witness must precede first test forward.')
        prepared = {p['sample_id']: npz(p['windows_path'], p['windows_sha256']) for p in parents}
        require([t['id'] for t in source['models']] == list(MODELS)
                and [t['id'] for t in registry['models']] == list(MODELS)
                and [t['id'] for t in audit['models']] == list(MODELS), 'Missing/reordered fixed models.')
        predictions = {}; native_archives = 0
        for task, item, prior in zip(source['models'], registry['models'], audit['models'], strict=True):
            model = read(pin(item['path'], item['sha256'])); mid = task['id']
            expected = {'id': mid, 'parent_count': 290, 'windows': 36898, 'native_frames': 1111808,
                'checkpoint_sha256': task['checkpoint_sha256'], 'model_state_before': task['model_state_sha256'],
                'model_state_after': task['model_state_sha256'], 'passed': True}
            match(model, {**expected, 'epoch': 10, 'global_step': 1590, 'fusion_mask': task['fusion_mask'],
                'training_performed': False, 'actual_reference_values_accessed': False}, 'Fixed checkpoint stream differs')
            match(item, expected, 'Top model receipt differs')
            match(prior, {'id': mid, 'parents': 290, 'windows': 36898, 'native_frames': 1111808,
                'checkpoint_sha256': task['checkpoint_sha256'], 'model_state_before': task['model_state_sha256'],
                'model_state_after': task['model_state_sha256'], 'bitexact_native_replay': True}, 'Prior CPU model audit differs')
            pin(task['checkpoint'], task['checkpoint_sha256'])
            require([p['sample_id'] for p in model['parents']] == ids, 'Complete ordered native archive coverage differs.')
            predictions[mid] = {}
            for p, entry in zip(parents, model['parents'], strict=True):
                record = read(pin(entry['path'], entry['sha256']))
                match(record, {'model_id': mid, 'sample_id': p['sample_id'], 'native_frame_count': p['native_frames'],
                    'window_count': p['windows'], 'archive_path': entry['archive_path'], 'archive_sha256': entry['archive_sha256'],
                    'checkpoint_sha256': task['checkpoint_sha256'], 'model_state_after': task['model_state_sha256'],
                    'actual_reference_values_accessed': False, 'training_performed': False, 'complete_EOF_consumed': True}, 'Parent receipt differs')
                arrays = npz(entry['archive_path'], entry['archive_sha256'])
                predictions[mid][p['sample_id']] = native_scores(arrays, prepared[p['sample_id']], p['native_frames'], p['windows'])
                native_archives += 1
            print(json.dumps({'audit_model_native_replay': mid, 'parents': 290, 'bitexact_F64': True}), flush=True)
        # Only after all twelve complete source archives pass does this auditor
        # open the publisher intervals and archived target arrays.
        reference = manifest['reference']
        require(reference == lock['reference'] and reference['sha256'] == REFERENCE_SHA
                and reference['expected_support_adjustments_sha256'] == ADJUSTMENTS_SHA
                and reference['policy'] == 'author_1based_inclusive_support_intersection', 'Original reference/policy identity differs.')
        reference_path = pin(reference['path'], REFERENCE_SHA)
        adjustments = read(pin(reference['expected_support_adjustments_path'], ADJUSTMENTS_SHA))
        labels_opened = True
        counts = {Path(r['video_path']).name: r['decoded_frames'] for r in inputs}
        require(len(counts) == 290, 'Duplicate input video basenames.')
        by_filename, actual_adjustments = parse_intervals(reference_path.read_bytes().decode('utf-8', errors='strict'), counts)
        require(actual_adjustments == adjustments and len(actual_adjustments) == 5, 'Five explicit frozen support intersections differ.')
        labels = {r['sample_id']: by_filename[Path(r['video_path']).name] for r in inputs}
        archived_labels = npz(resultdir/'reference_labels.npz', result['reference_labels_sha256'])
        require(set(archived_labels) == set(ids) and all(archived_labels[sid].dtype == np.uint8
                and np.array_equal(labels[sid], archived_labels[sid]) for sid in ids), 'Independently reconstructed native labels differ.')
        y, groups, canonical_mask, clusters, strata = component_layout(ids, unique, content, labels)
        require(len(clusters) == 289 and int((strata == 0).sum()) == 149 and int((strata == 1).sum()) == 140
                and sum(not labels[sid].any() for sid in ids) == 150, 'Fixed component/video strata differ.')
        saved = npz(resultdir/'bootstrap_arrays.npz', result['bootstrap_arrays_sha256'])
        array_ids = {'model_ids': MODELS, 'view_ids': VIEWS, 'endpoint_ids': ENDPOINTS,
            'contrast_ids': tuple(CONTRASTS), 'component_ids': tuple(clusters),
            'official_parent_ids': tuple(ids), 'canonical_parent_ids': tuple(unique)}
        for key, expected in array_ids.items(): require(saved[key].tolist() == list(expected), 'Bootstrap array ordering differs: ' + key)
        require(np.array_equal(saved['component_video_class'], strata), 'Saved component class strata differ.')
        weights = independent_draws(strata)
        require(saved['component_multiplicities'].dtype == np.uint16
                and np.array_equal(saved['component_multiplicities'], weights), 'Shared PCG64 class0-then-class1 draws differ.')
        require(saved['metric_draws_by_view_model_endpoint'].shape == (2, 12, 2, 10000)
                and saved['matched_seed_mean_effect_draws_by_view_contrast_endpoint'].shape == (2, 4, 2, 10000)
                and saved['point_metrics_by_view_model_endpoint'].shape == (2, 12, 2), 'Saved metric array coverage differs.')
        stats = result['statistics']
        match(stats, {'model_ids': list(MODELS), 'primary_view': VIEWS[0], 'primary_endpoint': ENDPOINTS[0],
            'primary_contrast': 'D_minus_B', 'views_always_reported_together': True, 'ensemble_predictions_used': False,
            'score_normalization_performed': False, 'score_smoothing_performed': False,
            'threshold_fitting_performed': False}, 'Statistics endpoints/options differ')
        match(stats['bootstrap'], {'replicates': 10000, 'seed': 20261023, 'normal_components': 149,
            'anomalous_components': 140, 'shared_across_all_twelve_models_both_endpoints_and_both_views': True,
            'frames_resampled_individually': False, 'training_seeds_resampled': False, 'rejected_draws': 0,
            'percentile_method': 'linear', 'multiplicity_adjustment': False}, 'Bootstrap contract differs')
        points = np.empty((2, 12, 2), np.float64); draws = np.empty((2, 12, 2, 10000), np.float64)
        maxima = {'points': 0., 'metric_draws': 0., 'weighted_sklearn': 0., 'summary': 0., 'contrast_draws': 0.}
        view_reports = {}; metric_started = True
        for vi, view in enumerate(VIEWS):
            selected = np.ones(len(y), np.bool_) if vi == 0 else canonical_mask
            vy, vg = y[selected], groups[selected]; viewstats = stats['views'][view]
            require(np.unique(vy).size == 2, 'Both fixed views require both pooled native frame classes.')
            expected_counts = {'parents': 290 if vi == 0 else 289, 'native_frames': len(vy),
                'normal_frames': int((vy == 0).sum()), 'anomalous_frames': int(vy.sum()), 'content_components': 289,
                'sensitivity': vi == 1}
            match(viewstats, expected_counts, 'Full view coverage/class counts differ')
            close(viewstats['anomaly_prevalence'], vy.mean(), 'Native anomaly prevalence')
            for label in (0, 1):
                totals = np.bincount(vg, weights=vy == label, minlength=289).astype(np.int64)
                require(np.array_equal(totals, saved['component_frame_class_counts_by_view'][vi, label]), 'Whole component native class counts differ.')
            for mi, mid in enumerate(MODELS):
                vector = np.concatenate([predictions[mid][sid] for sid in ids])[selected]
                point = np.array([roc_auc_score(vy, vector), average_precision_score(vy, vector)])
                actual, compression = sparse_tie_metrics(vy, vector, vg, weights)
                points[vi, mi] = point; draws[vi, mi] = actual
                maxima['points'] = max(maxima['points'], close(point, saved['point_metrics_by_view_model_endpoint'][vi, mi], 'All-view sklearn points'),
                    close(point, [viewstats['per_model'][mid][e] for e in ENDPOINTS], 'JSON point values'))
                maxima['metric_draws'] = max(maxima['metric_draws'], close(actual, saved['metric_draws_by_view_model_endpoint'][vi, mi], 'All10k independent metric draws'))
                for index in (7, 5555):
                    w = weights[index, vg]
                    expected = [roc_auc_score(vy, vector, sample_weight=w), average_precision_score(vy, vector, sample_weight=w)]
                    maxima['weighted_sklearn'] = max(maxima['weighted_sklearn'], close(actual[:, index], expected, 'Independent weighted sklearn draws'))
                for key, val in compression.items(): require(viewstats['exact_count_compression'][mid][key] == val, 'Exact-score compression counts differ.')
                print(json.dumps({'independent_metrics': mid, 'view': view, 'draws_per_endpoint': 10000}), flush=True)
            for arm in 'ABCD':
                pos = [MODELS.index(f's{s}-{arm}') for s in (42, 43, 44)]
                for ei, endpoint in enumerate(ENDPOINTS):
                    maxima['summary'] = max(maxima['summary'], summary_check(viewstats['variant_summary'][arm][endpoint],
                        points[vi, pos, ei], draws[vi, pos, ei].mean(axis=0)))
            for ci, (contrast, (left, right)) in enumerate(CONTRASTS.items()):
                a = [MODELS.index(f's{s}-{left}') for s in (42, 43, 44)]
                b = [MODELS.index(f's{s}-{right}') for s in (42, 43, 44)]
                for ei, endpoint in enumerate(ENDPOINTS):
                    effect = (draws[vi, a, ei] - draws[vi, b, ei]).mean(axis=0)
                    maxima['contrast_draws'] = max(maxima['contrast_draws'], close(effect,
                        saved['matched_seed_mean_effect_draws_by_view_contrast_endpoint'][vi, ci, ei], 'Matched contrast draws'))
                    summary = viewstats['paired_seed_contrasts'][contrast][endpoint]
                    maxima['summary'] = max(maxima['summary'], summary_check(summary, points[vi, a, ei]-points[vi, b, ei], effect))
                    require(summary['exploratory'] == (not (vi == 0 and contrast == 'D_minus_B' and ei == 0)), 'Primary/exploratory contrast status differs.')
            view_reports[view] = {**expected_counts, 'anomaly_prevalence': float(vy.mean()),
                'per_model': viewstats['per_model'], 'variant_summary': viewstats['variant_summary'],
                'paired_seed_contrasts': viewstats['paired_seed_contrasts']}
        for path, h in artifacts.items(): require(sha(path) == h, 'Consumed artifact changed during final audit: ' + path)
        pin(Path(__file__).resolve())
        report = {'schema': 'ucf_dense_results_audit_v1', 'purpose': 'independent_ucf_dense_final_results_reproduction',
            'status': 'completed', 'passed': True, 'started_utc': started, 'completed_utc': now(),
            'elapsed_seconds': time.monotonic()-start_time, 'execution_manifest': str(manifest_path),
            'execution_manifest_sha256': artifacts[str(manifest_path)], 'prediction_registry': str(registry_path),
            'prediction_registry_sha256': artifacts[str(registry_path)], 'prediction_audit': str(audit_path),
            'prediction_audit_sha256': artifacts[str(audit_path)], 'results_directory': str(resultdir),
            'results_sha256': artifacts[str(resultpath)], 'model_count': 12, 'parent_archives_replayed': native_archives,
            'native_frames_per_model': len(y), 'native_frame_scores_replayed': 12*len(y),
            'support_adjustments_independently_reproduced': actual_adjustments,
            'complete_290_reference_arrays_equal': True, 'canonical_components': len(clusters),
            'normal_components': 149, 'anomalous_components': 140, 'bootstrap_replicates': 10000,
            'shared_component_multiplicity_values_reproduced': int(weights.size),
            'model_endpoint_point_values_reproduced': int(points.size),
            'model_endpoint_bootstrap_values_reproduced': int(draws.size),
            'paired_contrast_bootstrap_values_reproduced': 2*4*2*10000,
            'variant_and_contrast_endpoint_summaries_reproduced': 2*(4+4)*2,
            'additional_weighted_sklearn_metric_values': 2*12*2*2,
            'all_numeric_comparisons_atol': 1e-12, 'maximum_absolute_differences': maxima,
            'both_views': view_reports, 'artifact_sha256': artifacts,
            'all_consumed_artifacts_unchanged': True, 'actual_reference_values_accessed': True,
            'all_twelve_complete_native_archives_authenticated_before_reference_parse': True,
            'independent_reference_and_metric_implementations': True,
            'production_scorer_reference_or_metrics_imported': False, 'draws_by_native_frames_expansion': False,
            'GPU_used': False, 'model_inference_performed': False, 'training_performed': False,
            'historically_pristine_test_claim': False, 'population_caption_benefit_claim': False,
            'scope': 'Independent CPU reproduction of saved values, exact native support, original intervals and conditional statistics. Authenticates saved model-state and GPU witness evidence; no independent GPU forward repeat or unknown recording/pretraining independence proof.'}
        write(output/'report.json', report)
        print(json.dumps({'status': 'completed', 'passed': True, 'report': str(output/'report.json'), 'report_sha256': sha(output/'report.json')}), flush=True)
        return report
    except BaseException as error:
        write(output/'failure.json', {'schema': 'ucf_dense_results_audit_v1', 'purpose': 'independent_ucf_dense_final_results_reproduction',
            'status': 'failed', 'passed': False, 'started_utc': started, 'failed_utc': now(),
            'error_type': type(error).__name__, 'error': str(error), 'actual_reference_values_accessed': labels_opened,
            'anomaly_metrics_started': metric_started, 'GPU_used': False, 'model_inference_performed': False,
            'artifact_sha256': artifacts})
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execution-manifest', type=Path, required=True)
    p.add_argument('--prediction-registry', type=Path, required=True)
    p.add_argument('--prediction-audit', type=Path, required=True)
    p.add_argument('--results-directory', type=Path, required=True)
    p.add_argument('--output-directory', type=Path, required=True)
    return run(p.parse_args(argv))


if __name__ == '__main__':
    main()
