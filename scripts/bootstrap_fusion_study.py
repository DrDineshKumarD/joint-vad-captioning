#!/usr/bin/env python3
"""Paired video uncertainty for the frozen three-seed, epoch-ten fusion study.

Only saved validation predictions, validation membership and study provenance
are read. Seeds are fixed fitted models: each bootstrap draws the same parent
videos for all twelve models, then averages the three seed-specific metric
differences. It neither pools 954 cases nor computes an ensemble-score metric.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
MASKS = {'A': {'semantic': False, 'reconstruction': False},
         'B': {'semantic': False, 'reconstruction': True},
         'C': {'semantic': True, 'reconstruction': False},
         'D': {'semantic': True, 'reconstruction': True}}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def weighted_rank_metrics(labels, scores, multiplicities):
    """Exact tied-score ROC-AUC and stepwise AP for multiple weighted samples."""
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1]
    counts = multiplicities[:, order]
    positive = np.add.reduceat(counts * labels[order], starts, axis=1)
    negative = np.add.reduceat(counts * (1 - labels[order]), starts, axis=1)
    cumulative_positive = np.cumsum(positive, axis=1)
    cumulative_negative = np.cumsum(negative, axis=1)
    npositive = positive.sum(axis=1)
    nnegative = negative.sum(axis=1)
    if np.any(npositive == 0) or np.any(nnegative == 0):
        raise ValueError('Both classes are required in every bootstrap sample.')
    # At descending score groups, negatives below the group contribute a win;
    # equal-scored negatives contribute half credit.
    auc = (positive * (nnegative[:, None] - cumulative_negative + .5 * negative)).sum(axis=1)
    auc = auc / (npositive * nnegative)
    denominator = cumulative_positive + cumulative_negative
    precision = np.divide(cumulative_positive, denominator,
                          out=np.zeros_like(cumulative_positive, dtype=np.float64), where=denominator != 0)
    ap = (positive / npositive[:, None] * precision).sum(axis=1)
    return {'video_roc_auc': auc, 'average_precision': ap}


def scalar_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {'equal_weight_mean': float(values.mean()), 'sample_sd_across_seeds': float(values.std(ddof=1)),
            'range': [float(values.min()), float(values.max())], 'seed_count': len(values),
            'values_in_seed_order': [float(value) for value in values]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-directory', type=Path,
                        default=ROOT / 'studies/fusion-study-20261016')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'reports/three_seed_fusion_study_20261016_bootstrap.json')
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--bootstrap-seed', type=int, default=20261016)
    args = parser.parse_args(argv)
    if args.replicates < 2:
        parser.error('--replicates must be at least two')
    if args.output.exists():
        raise FileExistsError(args.output)
    source_files = {}

    def track(path, role):
        path = Path(path).resolve()
        source_files[str(path)] = {'sha256': file_hash(path), 'bytes': path.stat().st_size, 'role': role}
        return path

    manifest_path = track(args.study_directory / 'manifest.json', 'locked_study_manifest')
    manifest = json.loads(manifest_path.read_text())
    if (manifest['seeds'] != list(SEEDS) or manifest['primary_epoch'] != 10
            or manifest['joint_epochs_per_variant'] != 10 or manifest['primary_contrast'] != 'D_minus_B'
            or manifest['test_evaluation_allowed'] is not False):
        raise ValueError('Use the locked three-seed epoch-ten validation study.')
    protocol_path = track(args.study_directory / 'experiment_protocol.txt', 'archived_study_protocol')
    if file_hash(protocol_path) != manifest['protocol_sha256']:
        raise ValueError('Archived study protocol differs from the locked manifest.')
    validation_path = track(Path(manifest['split_root']) / 'detection/val.jsonl', 'canonical_validation_membership_and_labels')
    if file_hash(validation_path) != manifest['validation_manifest_sha256']:
        raise ValueError('Validation membership changed from the locked study.')
    parents = read_jsonl(validation_path)
    parent_map = {row['sample_id']: row for row in parents}
    if (len(parents) != 318 or len(parent_map) != 318
            or len({row['content_group'] for row in parents}) != 318
            or any(row['split'] != 'val' or not row['is_content_canonical'] or not row['detection_eligible'] for row in parents)):
        raise ValueError('Expected 318 distinct canonical validation content groups.')
    identifiers = sorted(parent_map)
    labels = np.array([parent_map[sample_id]['binary_label'] for sample_id in identifiers], dtype=np.int64)
    normal, anomalous = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    if (len(normal), len(anomalous)) != (156, 162):
        raise ValueError('The frozen validation class counts differ.')
    tasks = {task['id']: task for task in manifest['tasks'] if task['stage'] == 'joint'}
    predictions, parent_hashes, model_context = {}, {}, {}
    for seed in SEEDS:
        parent_hashes[seed] = set()
        for variant in MASKS:
            key = f's{seed}-{variant}'
            run = Path(tasks[key]['run_directory'])
            prediction_path = track(run / 'validation/joint_epoch_010.json', f'{key}_fixed_epoch_10_validation')
            saved = json.loads(prediction_path.read_text())
            rows = saved['video_predictions']
            mapping = {row['sample_id']: row for row in rows}
            if (saved['split'] != 'validation' or len(rows) != 318 or len(mapping) != 318
                    or set(mapping) != set(identifiers)
                    or any(type(mapping[sample_id]['binary_label']) is not int
                           or mapping[sample_id]['binary_label'] != int(labels[index])
                           or not math.isfinite(mapping[sample_id]['anomaly_score'])
                           for index, sample_id in enumerate(identifiers))):
                raise ValueError('Prediction IDs, labels or scores differ: ' + key)
            provenance_path = track(run / 'provenance.json', f'{key}_training_provenance')
            provenance = json.loads(provenance_path.read_text())
            configuration = provenance['configuration']
            if (provenance['purpose'] != 'fusion_study' or provenance['seed'] != seed
                    or configuration['seed'] != seed or configuration['model']['fusion_mask'] != MASKS[variant]
                    or provenance['partial_training'] or provenance['partial_validation']
                    or provenance['test_targets_used_in_optimization']
                    or provenance['split_package_sha256'] != manifest['split_package_sha256']
                    or provenance.get('experiment_protocol_sha256') != manifest['protocol_sha256']):
                raise ValueError('Training provenance differs from the fixed study: ' + key)
            parent_hashes[seed].add(provenance['parent_checkpoint_sha256'])
            history_path = track(run / 'history.jsonl', f'{key}_complete_joint_training_history')
            history = read_jsonl(history_path)
            if ([entry['epoch'] for entry in history if entry['stage'] == 'joint'] != list(range(1, 11))
                    or history[-1]['global_step'] != 1590
                    or any(entry['training']['optimizer_updates'] != 159
                           or entry['training']['micro_batches'] != 1272 for entry in history)):
                raise ValueError('The complete matched training budget is absent: ' + key)
            scores = np.array([mapping[sample_id]['anomaly_score'] for sample_id in identifiers], dtype=np.float64)
            predictions[key] = {'scores': scores, 'saved': saved}
            model_context[key] = {'training_seed': seed, 'fusion_mask': MASKS[variant],
                                  'fixed_epoch': 10, 'global_step': 1590,
                                  'terminal_caption_eligible': saved['caption_grounding']['collapse_check_passed']}
        if len(parent_hashes[seed]) != 1:
            raise ValueError('Variants within a seed do not share one initialization.')

    # One common draw matrix preserves the dependence induced by evaluating every
    # model on the same videos. Training seeds themselves are not resampled.
    rng = np.random.default_rng(args.bootstrap_seed)
    multiplicities = np.zeros((args.replicates, 318), dtype=np.int64)
    multiplicities[:, normal] = rng.multinomial(156, np.full(156, 1 / 156), size=args.replicates)
    multiplicities[:, anomalous] = rng.multinomial(162, np.full(162, 1 / 162), size=args.replicates)
    points, bootstrap = {}, {}
    for key, prediction in predictions.items():
        scores = prediction['scores']
        point = weighted_rank_metrics(labels, scores, np.ones((1, 318), dtype=np.int64))
        points[key] = {name: float(values[0]) for name, values in point.items()}
        bootstrap[key] = weighted_rank_metrics(labels, scores, multiplicities)
        if (abs(points[key]['video_roc_auc'] - prediction['saved']['video_roc_auc']) > 1e-12
                or abs(points[key]['average_precision'] - prediction['saved']['video_average_precision']) > 1e-12):
            raise ValueError('Saved rank metrics were not reproduced: ' + key)
        # Independently check tie handling and weighted AP on three actual
        # bootstrap samples and on the unweighted point estimate for each model.
        for index in (None, 0, 17, 99):
            if index is not None and index >= args.replicates:
                continue
            weights = None if index is None else multiplicities[index]
            actual = points[key] if index is None else {name: values[index] for name, values in bootstrap[key].items()}
            if (abs(actual['video_roc_auc'] - roc_auc_score(labels, scores, sample_weight=weights)) > 1e-12
                    or abs(actual['average_precision'] - average_precision_score(labels, scores, sample_weight=weights)) > 1e-12):
                raise ValueError('Independent numerical cross-check failed: ' + key)

    variant_summaries = {variant: {metric: scalar_summary([points[f's{seed}-{variant}'][metric] for seed in SEEDS])
                                  for metric in ('video_roc_auc', 'average_precision')} for variant in MASKS}
    comparisons = {}
    for name, treatment, baseline, role in (('D_minus_B', 'D', 'B', 'primary'),
                                           ('C_minus_A', 'C', 'A', 'secondary_exploratory')):
        per_seed, summaries = {}, {}
        for metric in ('video_roc_auc', 'average_precision'):
            effects = [points[f's{seed}-{treatment}'][metric] - points[f's{seed}-{baseline}'][metric] for seed in SEEDS]
            for seed, effect in zip(SEEDS, effects):
                per_seed.setdefault(str(seed), {})[metric] = {'difference': float(effect), 'percentage_points': float(100 * effect)}
            # Mean of per-seed metric differences, NOT a metric of pooled cases
            # or averaged/ensembled prediction scores.
            mean_replicates = np.mean(np.stack([bootstrap[f's{seed}-{treatment}'][metric]
                                              - bootstrap[f's{seed}-{baseline}'][metric] for seed in SEEDS]), axis=0)
            bounds = np.quantile(mean_replicates, [.025, .975], method='linear')
            summaries[metric] = {'across_seed_effect_summary': scalar_summary(effects),
                'equal_weight_mean_difference_percentage_points': float(100 * np.mean(effects)),
                'sample_sd_of_seed_effects_percentage_points': float(100 * np.std(effects, ddof=1)),
                'seed_effect_range_percentage_points': [float(100 * min(effects)), float(100 * max(effects))],
                'paired_video_bootstrap_of_seed_mean': {'confidence_level': .95,
                    'percentile_interval': [float(value) for value in bounds],
                    'percentile_interval_percentage_points': [float(100 * value) for value in bounds],
                    'bootstrap_standard_error': float(np.std(mean_replicates, ddof=1)),
                    'interval_includes_zero': bool(bounds[0] <= 0 <= bounds[1])}}
        comparisons[name] = {'role': role, 'treatment': treatment, 'baseline': baseline,
                             'per_seed_effects': per_seed, 'metrics': summaries}
    report = {'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'purpose': 'Paired validation-video uncertainty for the frozen three-seed fixed-epoch fusion study',
        'data_split': 'val', 'primary_epoch': 10, 'primary_contrast': 'D_minus_B',
        'training_seeds': list(SEEDS), 'models_included': 12, 'all_seeds_and_variants_included': True,
        'selected_checkpoint_scores_used': False, 'caption_eligibility_filter_applied': False,
        'sample_counts': {'unique_validation_videos': 318, 'normal': 156, 'anomalous': 162,
                          'distinct_known_canonical_content_groups': 318},
        'method': {'name': 'Class-stratified paired parent-video bootstrap of the equal-weight mean seed effect',
            'replicates': args.replicates, 'bootstrap_seed': args.bootstrap_seed,
            'generator': 'numpy.random.Generator(PCG64)',
            'sampling': '156 normal and 162 anomalous videos sampled with replacement within class, using multinomial multiplicities.',
            'pairing': 'The identical sampled video multiplicities are used for every one of the twelve fitted models.',
            'aggregation': 'Calculate each model metric, form each matched seed difference, then average the three differences.',
            'confidence_interval': 'Two-sided 95% percentile interval; numpy.quantile method=linear.',
            'training_seeds_resampled': False, 'training_seed_uncertainty_in_video_interval': False,
            'auc_ties': 'Half credit for positive-negative pairs tied on score.',
            'average_precision': 'Stepwise precision-recall AP; complete equal-score groups enter together.',
            'numerical_crosscheck': 'Point metrics and three weighted replicates for each model agree with sklearn within 1e-12.',
            'p_values_computed': False, 'thresholds_refitted': False, 'false_positive_point_differences_tested': False,
            'multiplicity_adjustment': 'None; intervals are descriptive, not simultaneous confirmatory inference.'},
        'point_metrics_by_model': points, 'variant_metric_summaries_across_seeds': variant_summaries,
        'comparisons': comparisons, 'model_context': model_context,
        'shared_caption_initializer_sha256_by_seed': {str(seed): next(iter(values)) for seed, values in parent_hashes.items()},
        'source_files': source_files, 'reproduction_script_sha256': file_hash(Path(__file__)),
        'software': {'numpy': np.__version__, 'scikit_learn': sklearn.__version__},
        'test_data_read': False, 'gpu_used': False, 'training_performed': False,
        'limitations': ['The bootstrap interval is conditional on the three fitted seed-specific models; it does not estimate training-seed generalization uncertainty.',
            'Three matched seed effects are reported separately with their sample SD and range; n=3 is too small for strong power or broad significance claims.',
            'The same 318 videos appear across seeds; 954 seed-video rows are not treated as independent observations.',
            'Validation data informed pilot development and model selection. Fixed final epoch and primary contrast do not make this reused validation an untouched confirmation.',
            'Known canonical content groups are unique here, but unknown camera/event dependence and re-encoded overlap are not captured by a parent-video bootstrap.',
            'Class-stratified resampling conditions on the observed class ratio. AP depends on anomaly prevalence.',
            'No inferential claim is made from threshold-dependent false-positive count differences.',
            'These are sparse eight-clip video metrics, not dense frame-level benchmark results.',
            'The predefined primary D-minus-B contrast is retained irrespective of direction; secondary comparisons do not replace it.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'comparisons': comparisons}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
