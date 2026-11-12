"""Evaluation-only, exact XD rank metrics and paired component uncertainty.

This module opens no files. Its caller must first seal all six complete native
prediction streams, validate all references and the independent native-count
gate, and supply the predeclared test connected components. It never fits,
normalizes, reverses, clips or ensembles scores.

Bootstrap sufficient statistics are integer counts for each *exact* score tie
and component. Sparse multiplication applies whole-component multiplicities.
There is no score binning and no replicates-by-native-frames weight expansion.
Memory is bounded by one model/view and a caller-selected small draw chunk.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import (auc, average_precision_score,
                             precision_recall_curve, roc_auc_score)

from vad.xd_references import official_legacy_length


SEEDS = (42, 43, 44)
MODEL_IDS = tuple(f"s{seed}-{arm}" for seed in SEEDS for arm in ("B", "D"))
METRICS = ("roc_auc", "average_precision", "trapezoidal_pr_auc")
ENDPOINTS = ("legacy_trapezoidal_pr_auc", "native_roc_auc",
             "native_average_precision", "native_trapezoidal_pr_auc")
MAX_BOOTSTRAP_ATTEMPTS = 1_000_000
DEFAULT_BOOTSTRAP_CHUNK = 4


@dataclass(frozen=True)
class RankedClusterCounts:
    """Descending exact-score ties × components, positive/negative counts."""

    positive: csr_matrix
    negative: csr_matrix
    frame_count: int

    @property
    def distinct_score_count(self):
        return self.positive.shape[0]

    @property
    def cluster_count(self):
        return self.positive.shape[1]


def _binary_labels(values):
    labels = np.asarray(values)
    if (labels.ndim != 1 or not labels.size or labels.dtype.kind not in "biu"
            or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Need one nonempty vector of binary integer references.")
    return labels.astype(np.uint8, copy=False)


def _scores(values, count):
    scores = np.asarray(values)
    if (scores.shape != (count,) or scores.dtype.kind not in "iuf"
            or not np.isfinite(scores).all() or (scores < 0).any()
            or (scores > 1).any()):
        raise ValueError("Need exact native coverage by finite score probabilities in [0,1].")
    return scores.astype(np.float64, copy=False)


def build_ranked_cluster_counts(labels, scores, groups, cluster_count):
    """Sort once and retain exact score-tie/component integer sufficient counts."""
    labels = _binary_labels(labels)
    scores = _scores(scores, len(labels))
    groups = np.asarray(groups)
    if (type(cluster_count) is not int or cluster_count < 2
            or groups.shape != labels.shape or groups.dtype.kind not in "iu"
            or (groups < 0).any() or (groups >= cluster_count).any()):
        raise ValueError("Each frame needs a valid declared component index.")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ties = np.empty(len(labels), dtype=np.int64)
    ties[0] = 0
    np.cumsum(sorted_scores[1:] != sorted_scores[:-1], out=ties[1:])
    shape = (int(ties[-1]) + 1, cluster_count)
    sorted_labels, sorted_groups = labels[order], groups[order]
    positive = csr_matrix((sorted_labels.astype(np.int64), (ties, sorted_groups)), shape=shape)
    negative = csr_matrix(((1 - sorted_labels).astype(np.int64), (ties, sorted_groups)), shape=shape)
    positive.eliminate_zeros()
    negative.eliminate_zeros()
    return RankedClusterCounts(positive, negative, len(labels))


def _metric_columns(positive, negative):
    # Iterate draws to avoid several additional ties-by-chunk float matrices.
    result = {metric: np.empty(positive.shape[1], dtype=np.float64) for metric in METRICS}
    for index in range(positive.shape[1]):
        tp = np.cumsum(positive[:, index], dtype=np.int64)
        fp = np.cumsum(negative[:, index], dtype=np.int64)
        total_positive, total_negative = int(tp[-1]), int(fp[-1])
        if total_positive == 0 or total_negative == 0:
            raise ValueError("Every scored draw must contain both reference classes.")
        # Zero-mass ties have the previous precision, including initial (0,1).
        precision = np.ones(len(tp), dtype=np.float64)
        np.divide(tp, tp + fp, out=precision, where=(tp + fp) > 0)
        previous_precision = np.empty_like(precision)
        previous_precision[0], previous_precision[1:] = 1., precision[:-1]
        delta_tp, delta_fp = positive[:, index], negative[:, index]
        result["average_precision"][index] = np.dot(delta_tp, precision) / total_positive
        result["trapezoidal_pr_auc"][index] = (
            np.dot(delta_tp, (previous_precision + precision) * .5) / total_positive)
        # Tied positives and negatives receive the usual half-credit for ROC.
        result["roc_auc"][index] = (
            np.dot(delta_fp, tp.astype(np.float64) - delta_tp * .5)
            / (float(total_positive) * total_negative))
    return result


def weighted_rank_metrics(prepared, multiplicities, chunk_size=DEFAULT_BOOTSTRAP_CHUNK):
    """Return exact-tie ROC, sklearn-style AP and trapezoidal PR for each draw.

    ``multiplicities[r,g]`` is the nonnegative integer number of occurrences of
    component g in draw r. The same integer weights apply to every frame of it.
    Chunks affect memory/execution only, never sampling, ranking or estimates.
    """
    weights = np.asarray(multiplicities)
    if (not isinstance(prepared, RankedClusterCounts) or weights.ndim != 2
            or weights.shape[1] != prepared.cluster_count or not weights.shape[0]
            or weights.dtype.kind not in "iu" or (weights < 0).any()
            or type(chunk_size) is not int or chunk_size < 1):
        raise ValueError("Need integer nonnegative component multiplicities and a positive chunk size.")
    # Keep sparse integer accumulation and cumulative counts below int64 limits.
    if int(weights.max()) * prepared.frame_count > np.iinfo(np.int64).max:
        raise ValueError("Weighted native frame count would overflow integer sufficient statistics.")
    result = {metric: np.empty(len(weights), dtype=np.float64) for metric in METRICS}
    for start in range(0, len(weights), chunk_size):
        end = min(start + chunk_size, len(weights))
        chunk = weights[start:end].astype(np.int64, copy=False).T
        positive = prepared.positive @ chunk
        negative = prepared.negative @ chunk
        for metric, values in _metric_columns(positive, negative).items():
            result[metric][start:end] = values
    return result


def _canonical_data(records, labels_by_clip, cluster_by_clip):
    if (not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records
            or not isinstance(labels_by_clip, Mapping) or not isinstance(cluster_by_clip, Mapping)):
        raise ValueError("Need canonical parent records and complete reference/component mappings.")
    identifiers = []
    for row in records:
        if (not isinstance(row, Mapping) or not isinstance(row.get("sample_id"), str)
                or not row["sample_id"].strip() or type(row.get("frame_count")) is not int
                or row["frame_count"] < 1):
            raise ValueError("Each parent needs one nonempty ID and positive integer native count.")
        identifiers.append(row["sample_id"])
    if (len(set(identifiers)) != len(identifiers) or set(identifiers) != set(labels_by_clip)
            or set(identifiers) != set(cluster_by_clip)):
        raise ValueError("Unique parent, reference and component memberships must match exactly.")
    cluster_ids, cluster_indices, labels, groups, legacy_mask, parent_lengths = [], {}, [], [], [], []
    for row in records:
        sample, count = row["sample_id"], row["frame_count"]
        cluster = cluster_by_clip[sample]
        if not isinstance(cluster, str) or not cluster.strip():
            raise ValueError("Every parent needs a nonempty declared component ID.")
        if cluster not in cluster_indices:
            cluster_indices[cluster] = len(cluster_ids)
            cluster_ids.append(cluster)
        targets = _binary_labels(labels_by_clip[sample])
        if targets.shape != (count,):
            raise ValueError("Native target count differs from canonical parent count.")
        length = official_legacy_length(count)
        labels.append(targets)
        groups.append(np.full(count, cluster_indices[cluster], dtype=np.int32))
        legacy_mask.append(np.arange(count) < length)
        parent_lengths.append({"sample_id": sample, "native_frame_count": count,
                               "legacy_frame_count": length, "omitted_tail_frames": count - length})
    if len(cluster_ids) < 2:
        raise ValueError("At least two declared components are needed for uncertainty.")
    labels, groups, legacy_mask = np.concatenate(labels), np.concatenate(groups), np.concatenate(legacy_mask)
    if (len(np.unique(labels)) != 2 or len(np.unique(labels[legacy_mask])) != 2):
        raise ValueError("Native and legacy supports must both contain both reference classes.")
    return labels, groups, legacy_mask, cluster_ids, parent_lengths


def _draw_multiplicities(labels, groups, legacy_mask, cluster_ids, replicates, seed, max_attempts):
    if (type(replicates) is not int or replicates < 2 or type(seed) is not int or seed < 0
            or type(max_attempts) is not int or not replicates <= max_attempts <= MAX_BOOTSTRAP_ATTEMPTS):
        raise ValueError("Need >=2 draws, nonnegative seed and a bounded attempt limit covering draws.")
    count = len(cluster_ids)
    totals = []
    for mask in (np.ones(len(labels), dtype=bool), legacy_mask):
        positive = np.bincount(groups[mask], weights=labels[mask], minlength=count).astype(np.int64)
        negative = np.bincount(groups[mask], weights=1 - labels[mask], minlength=count).astype(np.int64)
        totals.append((positive, negative))
    rng = np.random.default_rng(seed)
    accepted, accepted_count, rejected, attempts = [], 0, 0, 0
    while accepted_count < replicates:
        remaining = max_attempts - attempts
        if remaining == 0:
            raise ValueError(f"Unable to draw {replicates} two-class component replicates within "
                             f"{max_attempts} attempts; accepted={accepted_count}, rejected={rejected}.")
        size = min(replicates - accepted_count, remaining, 16384)
        weights = rng.multinomial(count, np.full(count, 1 / count), size=size)
        valid = np.ones(size, dtype=bool)
        for positive, negative in totals:
            valid &= (weights @ positive > 0) & (weights @ negative > 0)
        accepted.append(weights[valid])
        accepted_count += int(valid.sum())
        rejected += int((~valid).sum())
        attempts += size
    metadata = {"cluster_ids_in_canonical_first_occurrence_order": list(cluster_ids),
        "replicates": replicates, "seed": seed, "attempts": attempts,
        "maximum_attempts": max_attempts, "rejected_single_class_draws": rejected,
        "two_class_requirement": "both_native_and_legacy_supports",
        "generator": "numpy.random.Generator(PCG64)",
        "sampling": "G equally likely whole components drawn G times with replacement; multinomial multiplicities"}
    return np.concatenate(accepted), metadata


def draw_cluster_multiplicities(records, labels_by_clip, cluster_by_clip, replicates=10000,
                               seed=20261021, max_attempts=MAX_BOOTSTRAP_ATTEMPTS):
    """Generate one reproducible accepted draw matrix shared by every model/view."""
    labels, groups, mask, clusters, _ = _canonical_data(records, labels_by_clip, cluster_by_clip)
    return _draw_multiplicities(labels, groups, mask, clusters, replicates, seed, max_attempts)


def _summary(values):
    return {"equal_weight_mean": float(np.mean(values)),
            "sample_SD_across_source_seeds": float(np.std(values, ddof=1)),
            "values_in_seed_order": [float(value) for value in values]}


def _sklearn_metrics(labels, scores, weights=None):
    precision, recall, _ = precision_recall_curve(labels, scores, sample_weight=weights)
    return {"roc_auc": float(roc_auc_score(labels, scores, sample_weight=weights)),
            "average_precision": float(average_precision_score(labels, scores, sample_weight=weights)),
            "trapezoidal_pr_auc": float(auc(recall, precision))}


def evaluate_paired_models(records, predictions_by_model, labels_by_clip, cluster_by_clip,
                           bootstrap_replicates=10000, bootstrap_seed=20261021,
                           max_attempts=MAX_BOOTSTRAP_ATTEMPTS,
                           bootstrap_chunk_size=DEFAULT_BOOTSTRAP_CHUNK):
    """Return JSON-native statistics and an array artifact suitable for an NPZ.

    Predictions are ``{model_id: {sample_id: one-dimensional native scores}}``;
    all six IDs must be supplied. Score vectors are never truncated in storage.
    The primary endpoint uses a separate fixed prefix mask for every parent.
    The artifact contains metadata, cluster multiplicities and six-model draw
    arrays with shape (6,4,R), plus paired mean-effect draws with shape (4,R).
    Sorting and sparse accumulation occur one model and one view at a time.
    """
    if not isinstance(predictions_by_model, Mapping) or set(predictions_by_model) != set(MODEL_IDS):
        raise ValueError("All six fixed B/D models and no replacements are required.")
    labels, groups, mask, cluster_ids, lengths = _canonical_data(records, labels_by_clip, cluster_by_clip)
    identifiers = [row["sample_id"] for row in records]
    # All six coverage gates precede drawing or computing even one metric.
    for model in MODEL_IDS:
        rows = predictions_by_model[model]
        if not isinstance(rows, Mapping) or set(rows) != set(identifiers):
            raise ValueError("Every model must cover the exact parent membership.")
        for row in records:
            _scores(rows[row["sample_id"]], row["frame_count"])
    weights, bootstrap = _draw_multiplicities(labels, groups, mask, cluster_ids,
        bootstrap_replicates, bootstrap_seed, max_attempts)
    per_model, draws, checks = {}, np.empty((6, 4, bootstrap_replicates)), 0
    for model_index, model in enumerate(MODEL_IDS):
        vector = np.concatenate([_scores(predictions_by_model[model][sample], count["native_frame_count"])
                                 for sample, count in zip(identifiers, lengths, strict=True)])
        per_model[model] = {}
        for view, view_mask in (("legacy", mask), ("native", np.ones(len(labels), dtype=bool))):
            view_labels, view_scores, view_groups = labels[view_mask], vector[view_mask], groups[view_mask]
            prepared = build_ranked_cluster_counts(view_labels, view_scores, view_groups, len(cluster_ids))
            unit = np.ones((1, len(cluster_ids)), dtype=np.int64)
            point = weighted_rank_metrics(prepared, unit, bootstrap_chunk_size)
            expected = _sklearn_metrics(view_labels, view_scores)
            if not all(np.isclose(point[key][0], expected[key], rtol=0, atol=1e-12) for key in METRICS):
                raise ValueError("Independent unweighted sklearn rank-metric crosscheck failed.")
            checks += 3
            result = weighted_rank_metrics(prepared, weights, bootstrap_chunk_size)
            for draw_index in sorted({0, min(17, bootstrap_replicates - 1), min(99, bootstrap_replicates - 1)}):
                frame_weights = weights[draw_index, view_groups]
                expected = _sklearn_metrics(view_labels, view_scores, frame_weights)
                if not all(np.isclose(result[key][draw_index], expected[key], rtol=0, atol=1e-12)
                           for key in METRICS):
                    raise ValueError("Independent weighted sklearn rank-metric crosscheck failed.")
                checks += 3
            for metric in METRICS:
                endpoint = f"{view}_{metric}"
                if endpoint in ENDPOINTS:
                    endpoint_index = ENDPOINTS.index(endpoint)
                    per_model[model][endpoint] = float(point[metric][0])
                    draws[model_index, endpoint_index] = result[metric]
            del prepared, result
    arms = {arm: {endpoint: _summary([per_model[f"s{seed}-{arm}"][endpoint] for seed in SEEDS])
                  for endpoint in ENDPOINTS} for arm in ("B", "D")}
    effect_draws = np.mean(draws[1::2] - draws[::2], axis=0)
    contrasts = {}
    for index, endpoint in enumerate(ENDPOINTS):
        values = [per_model[f"s{seed}-D"][endpoint] - per_model[f"s{seed}-B"][endpoint] for seed in SEEDS]
        interval = np.quantile(effect_draws[index], (.025, .975), method="linear")
        contrasts[endpoint] = {**_summary(values),
            "per_seed_D_minus_B": {str(seed): float(value) for seed, value in zip(SEEDS, values, strict=True)},
            "conditional_cluster_95_percentile_interval": interval.tolist(),
            "interval_includes_zero": bool(interval[0] <= 0 <= interval[1])}
    supports = {}
    for name, selected in (("native", np.ones(len(labels), dtype=bool)), ("legacy", mask)):
        values = labels[selected]
        supports[name] = {"frames": len(values), "anomalous_frames": int(values.sum()),
            "normal_frames": int(len(values) - values.sum()), "anomaly_prevalence": float(values.mean())}
    bootstrap.update({"unit": "whole_declared_connected_component", "distinct_clusters": len(cluster_ids),
        "same_cluster_draws_for_all_six_models_and_both_supports": True,
        "all_parents_and_native_frames_in_each_drawn_cluster_retained_before_fixed_support_view": True,
        "seeds_resampled": False, "frames_resampled_individually": False,
        "conditional_on_fitted_models_and_two_class_draws": True,
        "confidence_level": .95, "percentile_method": "linear",
        "multiplicity_adjustment": "none; descriptive conditional intervals",
        "independent_sklearn_metric_crosschecks": checks})
    statistics = {"purpose": "fixed_XD_pooled_exact_rank_paired_component_evaluation",
        "training_seeds": list(SEEDS), "distinct_parent_clips": len(records),
        "primary_endpoint": ENDPOINTS[0], "primary_contrast": "mean_matched_seed_D_minus_B_legacy_trapezoidal_pr_auc",
        "secondary_endpoints": list(ENDPOINTS[1:]), "supports": supports,
        "legacy_support_definition": "first_16_floor_N_minus_1_over_16_native_positions_per_parent",
        "parent_support_lengths": lengths, "per_model": per_model, "arm_summary": arms,
        "matched_contrasts": contrasts, "bootstrap": bootstrap,
        "implementation": {"exact_score_ties": True, "score_binning": False,
            "integer_sparse_tie_by_component_counts": True, "bootstrap_chunk_size": bootstrap_chunk_size,
            "replicates_by_native_frames_weight_expansion": False},
        "score_normalization_performed": False, "score_ensemble_performed": False,
        "threshold_fitting_performed": False, "pixel_localization_metric": False,
        "limits": ["Conditional intervals keep fitted source seeds fixed; seed sample SD is separate.",
            "Known connected components preserve declared dependence, not proof of footage independence.",
            "Trapezoidal PR-AUC and sklearn average precision differ; both depend on support/prevalence.",
            "Native overlapping full-field inference is not the publisher's exact five-crop I3D benchmark."]}
    artifact = {"metadata": {"purpose": "XD_shared_component_bootstrap_reproduction_artifact",
        "model_ids": list(MODEL_IDS), "endpoints": list(ENDPOINTS), "bootstrap": dict(bootstrap),
        "cluster_by_clip": {sample: cluster_by_clip[sample] for sample in identifiers}},
        "cluster_multiplicities": weights, "metric_draws_by_model": draws,
        "equal_weight_seed_mean_D_minus_B_draws": effect_draws}
    return statistics, artifact
