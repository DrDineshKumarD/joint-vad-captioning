"""Evaluation-only pooled temporal metrics and paired parent-clip uncertainty.

This module reads no files. Only an explicitly invoked evaluation caller supplies
already aligned reference labels; target-free inference must not import it.
"""
from __future__ import annotations

import math
import numbers
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.bootstrap_fusion_study import weighted_rank_metrics

SEEDS = (42, 43, 44)
MODEL_IDS = tuple(f's{seed}-{arm}' for seed in SEEDS for arm in ('B', 'D'))
METRICS = ('frame_roc_auc', 'frame_average_precision')


def _targets(records, labels_by_clip):
    if not records or not isinstance(labels_by_clip, dict):
        raise ValueError('Need parent records and an explicit reference mapping.')
    ids = [r['sample_id'] for r in records]
    if len(set(ids)) != len(ids) or set(ids) != set(labels_by_clip):
        raise ValueError('Reference and unique input parent IDs must match exactly.')
    labels, groups, keys = [], [], []
    for group, row in enumerate(records):
        count = row['frame_count']
        if type(count) is not int or count < 1:
            raise ValueError('Frame counts must be positive integers.')
        raw = np.asarray(labels_by_clip[row['sample_id']])
        if (raw.shape != (count,) or raw.dtype.kind not in 'biu'
                or not np.isin(raw, [0, 1]).all()):
            raise ValueError('Each native frame needs one binary integer reference.')
        labels.extend(raw.tolist())
        groups.extend([group] * count)
        keys.extend((row['sample_id'], i) for i in range(1, count + 1))
    labels = np.asarray(labels, dtype=np.int64)
    if len(np.unique(labels)) != 2:
        raise ValueError('Pooled temporal rank metrics require both classes.')
    return labels, np.asarray(groups, dtype=np.int64), keys


def align_frame_predictions(records, prediction_rows, labels_by_clip):
    """Require every original frame once in canonical order, preserving raw scores."""
    labels, groups, keys = _targets(records, labels_by_clip)
    if len(prediction_rows) != len(keys):
        raise ValueError('Prediction count differs from complete native frame coverage.')
    scores = []
    for row, expected in zip(prediction_rows, keys, strict=True):
        if (not isinstance(row, dict) or type(row.get('frame_index')) is not int
                or (row.get('sample_id'), row.get('frame_index')) != expected):
            raise ValueError('Prediction parent/frame ordering, uniqueness or coverage differs.')
        value = row.get('anomaly_score')
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('Require finite native frame probabilities in [0,1].')
        scores.append(float(value))
    return labels, np.asarray(scores, dtype=np.float64), groups


def draw_clip_multiplicities(records, labels_by_clip, replicates=10000, seed=20261020):
    """Draw whole parents jointly; redraw class-degenerate samples explicitly."""
    labels, groups, _ = _targets(records, labels_by_clip)
    if type(replicates) is not int or replicates < 2:
        raise ValueError('At least two parent-clip bootstrap replicates are required.')
    count = len(records)
    positive = np.bincount(groups, weights=labels, minlength=count).astype(np.int64)
    negative = np.bincount(groups, weights=1 - labels, minlength=count).astype(np.int64)
    rng = np.random.default_rng(seed)
    accepted, rejected, attempts = [], 0, 0
    # Rejection conditions on both classes; record it rather than assigning AUC0.5.
    while sum(len(part) for part in accepted) < replicates:
        needed = replicates - sum(len(part) for part in accepted)
        weights = rng.multinomial(count, np.full(count, 1 / count), size=needed)
        valid = (weights @ positive > 0) & (weights @ negative > 0)
        accepted.append(weights[valid])
        rejected += int((~valid).sum())
        attempts += needed
        if attempts > 1000 * replicates:
            raise ValueError('Unable to draw enough two-class parent-clip samples.')
    return np.concatenate(accepted, axis=0), rejected


def _summary(values):
    return {'equal_weight_mean': float(np.mean(values)),
            'sample_SD_across_source_seeds': float(np.std(values, ddof=1)),
            'values_in_seed_order': [float(v) for v in values]}


def evaluate_paired_models(records, predictions_by_model, labels_by_clip,
                           bootstrap_replicates=10000, bootstrap_seed=20261020):
    """Score all six fixed source models without normalization or threshold fitting."""
    if set(predictions_by_model) != set(MODEL_IDS):
        raise ValueError('All six predeclared B/D models and no replacements are required.')
    scores, per_model = {}, {}
    for identifier in MODEL_IDS:
        if any(row.get('model_id', identifier) != identifier for row in predictions_by_model[identifier]):
            raise ValueError('Prediction rows name a different source model.')
        labels, vector, groups = align_frame_predictions(
            records, predictions_by_model[identifier], labels_by_clip)
        scores[identifier] = vector
        per_model[identifier] = {'frame_roc_auc': float(roc_auc_score(labels, vector)),
                                'frame_average_precision': float(average_precision_score(labels, vector))}
    cluster_weights, rejected = draw_clip_multiplicities(
        records, labels_by_clip, bootstrap_replicates, bootstrap_seed)
    draws = {identifier: {metric: np.empty(bootstrap_replicates) for metric in METRICS}
             for identifier in MODEL_IDS}
    crosschecks = 0
    for start in range(0, bootstrap_replicates, 256):
        end = min(start + 256, bootstrap_replicates)
        # All frames of a sampled clip share its multiplicity; neighboring frames
        # are never independently sampled, and every model receives the same draw.
        weights = cluster_weights[start:end, groups]
        for identifier in MODEL_IDS:
            result = weighted_rank_metrics(labels, scores[identifier], weights)
            draws[identifier]['frame_roc_auc'][start:end] = result['video_roc_auc']
            draws[identifier]['frame_average_precision'][start:end] = result['average_precision']
            for index in (0, 17, 99):
                if start <= index < end:
                    expected = (roc_auc_score(labels, scores[identifier], sample_weight=weights[index-start]),
                                average_precision_score(labels, scores[identifier], sample_weight=weights[index-start]))
                    actual = (result['video_roc_auc'][index-start], result['average_precision'][index-start])
                    if not np.allclose(actual, expected, rtol=0, atol=1e-12):
                        raise ValueError('Independent weighted rank-metric crosscheck failed.')
                    crosschecks += 2
    arm_summary = {arm: {metric: _summary([per_model[f's{s}-{arm}'][metric] for s in SEEDS])
                         for metric in METRICS} for arm in ('B', 'D')}
    contrasts = {}
    for metric in METRICS:
        values = [per_model[f's{s}-D'][metric] - per_model[f's{s}-B'][metric] for s in SEEDS]
        distribution = np.mean([draws[f's{s}-D'][metric] - draws[f's{s}-B'][metric]
                                for s in SEEDS], axis=0)
        interval = np.quantile(distribution, [.025, .975], method='linear')
        contrasts[metric] = {**_summary(values),
            'per_seed_D_minus_B': {str(s): float(v) for s, v in zip(SEEDS, values)},
            'conditional_parent_clip_95_percentile_interval': interval.tolist(),
            'interval_includes_zero': bool(interval[0] <= 0 <= interval[1])}
    return {'purpose': 'predeclared_pooled_temporal_source_transfer_metrics',
        'distinct_parent_clips': len(records), 'original_frames': len(labels),
        'normal_frames': int((labels == 0).sum()), 'anomalous_frames': int(labels.sum()),
        'primary_endpoint': 'pooled_original_frame_ROC_AUC',
        'primary_contrast': 'mean_matched_seed_D_minus_B_frame_roc_auc',
        'per_model': per_model, 'arm_summary': arm_summary, 'matched_contrasts': contrasts,
        'bootstrap': {'unit': 'whole_parent_clip', 'replicates': bootstrap_replicates,
            'seed': bootstrap_seed, 'rejected_single_class_draws': rejected,
            'same_clip_draws_for_all_six_models': True, 'seeds_resampled': False,
            'independent_sklearn_crosschecks': crosschecks,
            'conditional_on_fitted_models_and_two_class_draws': True},
        'score_normalization_performed': False, 'score_ensemble_performed': False,
        'threshold_fitting_performed': False, 'pixel_localization_metric': False,
        'limits': ['Sparse source-bag training differs from dense native-frame transfer.',
            'Only twelve parent clips in the official Ped2 evaluation; intervals are descriptive.',
            'Conditional intervals exclude source-seed uncertainty and unknown recording dependence.',
            'Source-target footage overlap independence must be audited separately.']}
