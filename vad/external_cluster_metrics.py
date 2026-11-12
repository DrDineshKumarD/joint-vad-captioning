"""Evaluation-only frame metrics with a paired, declared-cluster bootstrap.

This module reads no files. A locked caller supplies complete native-frame
predictions, labels, and cluster membership after sealing every prediction file.
The returned statistics and bootstrap artifact contain only JSON-native types.
"""
from __future__ import annotations

import math
import numbers

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.bootstrap_fusion_study import weighted_rank_metrics

SEEDS = (42, 43, 44)
MODEL_IDS = tuple(f"s{seed}-{arm}" for seed in SEEDS for arm in ("B", "D"))
METRICS = ("frame_roc_auc", "frame_average_precision")
MAX_BOOTSTRAP_ATTEMPTS = 1_000_000
BOOTSTRAP_CHUNK = 256


def _targets(records, labels_by_clip, cluster_by_clip):
    if (not isinstance(records, (list, tuple)) or not records
            or not isinstance(labels_by_clip, dict)
            or not isinstance(cluster_by_clip, dict)):
        raise ValueError("Need canonical parent records and explicit reference/cluster mappings.")
    identifiers = []
    for row in records:
        if (not isinstance(row, dict) or not isinstance(row.get("sample_id"), str)
                or not row["sample_id"].strip()
                or type(row.get("frame_count")) is not int or row["frame_count"] < 1):
            raise ValueError("Each parent needs a nonempty ID and positive integer native frame count.")
        identifiers.append(row["sample_id"])
    if (len(set(identifiers)) != len(identifiers)
            or set(identifiers) != set(labels_by_clip)
            or set(identifiers) != set(cluster_by_clip)):
        raise ValueError("Unique parent, reference and cluster memberships must match exactly.")

    cluster_ids, cluster_indices = [], {}
    labels, groups, keys = [], [], []
    for row in records:
        identifier, count = row["sample_id"], row["frame_count"]
        cluster = cluster_by_clip[identifier]
        if not isinstance(cluster, str) or not cluster.strip():
            raise ValueError("Every parent needs one nonempty declared cluster ID.")
        if cluster not in cluster_indices:
            cluster_indices[cluster] = len(cluster_ids)
            cluster_ids.append(cluster)
        raw = np.asarray(labels_by_clip[identifier])
        if (raw.shape != (count,) or raw.dtype.kind not in "biu"
                or not np.isin(raw, [0, 1]).all()):
            raise ValueError("Each native frame needs exactly one binary integer reference.")
        labels.extend(raw.tolist())
        groups.extend([cluster_indices[cluster]] * count)
        keys.extend((identifier, index) for index in range(1, count + 1))
    if len(cluster_ids) < 2:
        raise ValueError("At least two declared clusters are required for cluster uncertainty.")
    labels = np.asarray(labels, dtype=np.int64)
    if len(np.unique(labels)) != 2:
        raise ValueError("Pooled frame rank metrics require both reference classes.")
    return labels, np.asarray(groups, dtype=np.int64), keys, cluster_ids


def _aligned_scores(prediction_rows, keys):
    if not isinstance(prediction_rows, (list, tuple)) or len(prediction_rows) != len(keys):
        raise ValueError("Prediction count differs from complete native frame coverage.")
    scores = []
    for row, expected in zip(prediction_rows, keys, strict=True):
        if (not isinstance(row, dict) or type(row.get("frame_index")) is not int
                or (row.get("sample_id"), row.get("frame_index")) != expected):
            raise ValueError("Prediction parent/frame ordering, uniqueness or native coverage differs.")
        score = row.get("anomaly_score")
        if (isinstance(score, (bool, np.bool_)) or not isinstance(score, numbers.Real)
                or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError("Require finite native frame probabilities in [0,1].")
        scores.append(float(score))
    return np.asarray(scores, dtype=np.float64)


def align_frame_predictions(records, prediction_rows, labels_by_clip, cluster_by_clip):
    """Return labels, unmodified scores and one common cluster index per frame."""
    labels, groups, keys, _ = _targets(records, labels_by_clip, cluster_by_clip)
    return labels, _aligned_scores(prediction_rows, keys), groups


def _draw_multiplicities(labels, groups, cluster_ids, replicates, seed, max_attempts):
    if type(replicates) is not int or replicates < 2:
        raise ValueError("At least two cluster bootstrap replicates are required.")
    if (type(max_attempts) is not int or not replicates <= max_attempts <= MAX_BOOTSTRAP_ATTEMPTS):
        raise ValueError("Attempt limit must cover replicates and cannot exceed 1,000,000.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap seed must be a nonnegative integer.")
    count = len(cluster_ids)
    positive = np.bincount(groups, weights=labels, minlength=count).astype(np.int64)
    negative = np.bincount(groups, weights=1 - labels, minlength=count).astype(np.int64)
    rng = np.random.default_rng(seed)
    accepted, accepted_count, rejected, attempts = [], 0, 0, 0
    while accepted_count < replicates:
        remaining = max_attempts - attempts
        if remaining == 0:
            raise ValueError(f"Unable to draw {replicates} two-class cluster replicates "
                             f"within {max_attempts} attempts; accepted={accepted_count}, "
                             f"rejected_single_class={rejected}.")
        batch_size = min(replicates - accepted_count, remaining, 16384)
        weights = rng.multinomial(count, np.full(count, 1 / count), size=batch_size)
        valid = (weights @ positive > 0) & (weights @ negative > 0)
        accepted.append(weights[valid])
        accepted_count += int(valid.sum())
        rejected += int((~valid).sum())
        attempts += batch_size
    return np.concatenate(accepted, axis=0), {
        "cluster_ids_in_canonical_first_occurrence_order": list(cluster_ids),
        "replicates": replicates, "seed": seed, "attempts": attempts,
        "maximum_attempts": max_attempts,
        "rejected_single_class_draws": rejected,
        "generator": "numpy.random.Generator(PCG64)",
        "sampling": "G draws with replacement from G equally likely declared clusters; multinomial multiplicities",
    }


def draw_cluster_multiplicities(records, labels_by_clip, cluster_by_clip,
                               replicates=10000, seed=20261021,
                               max_attempts=MAX_BOOTSTRAP_ATTEMPTS):
    """Return accepted whole-cluster multiplicities and explicit rejection counts."""
    labels, groups, _, cluster_ids = _targets(records, labels_by_clip, cluster_by_clip)
    return _draw_multiplicities(labels, groups, cluster_ids, replicates, seed, max_attempts)


def _summary(values):
    return {"equal_weight_mean": float(np.mean(values)),
            "sample_SD_across_source_seeds": float(np.std(values, ddof=1)),
            "values_in_seed_order": [float(value) for value in values]}


def evaluate_paired_models(records, predictions_by_model, labels_by_clip, cluster_by_clip,
                           bootstrap_replicates=10000, bootstrap_seed=20261021,
                           max_attempts=MAX_BOOTSTRAP_ATTEMPTS):
    """Return ``(statistics, artifact)`` for all six fixed source B/D models.

    The artifact retains the common cluster multiplicities and all scalar metric
    draws. The caller must save it separately and bind its hash to the results.
    Frames and fitted training seeds are never independently resampled.
    """
    if not isinstance(predictions_by_model, dict) or set(predictions_by_model) != set(MODEL_IDS):
        raise ValueError("All six predeclared B/D models and no replacements are required.")
    labels, groups, keys, cluster_ids = _targets(records, labels_by_clip, cluster_by_clip)
    scores, per_model = {}, {}
    for identifier in MODEL_IDS:
        rows = predictions_by_model[identifier]
        scores[identifier] = _aligned_scores(rows, keys)
        if any(row.get("model_id", identifier) != identifier for row in rows):
            raise ValueError("Prediction rows name a different source model.")
    # All six coverage contracts and the bounded bootstrap must pass before
    # calculating even one performance value.
    cluster_weights, draw_metadata = _draw_multiplicities(
        labels, groups, cluster_ids, bootstrap_replicates, bootstrap_seed, max_attempts)
    crosschecks = 0
    for identifier in MODEL_IDS:
        vector = scores[identifier]
        point = weighted_rank_metrics(labels, vector, np.ones((1, len(labels)), dtype=np.int64))
        actual = (float(point["video_roc_auc"][0]), float(point["average_precision"][0]))
        expected = (roc_auc_score(labels, vector), average_precision_score(labels, vector))
        if not np.allclose(actual, expected, rtol=0, atol=1e-12):
            raise ValueError("Independent unweighted rank-metric crosscheck failed.")
        crosschecks += 2
        per_model[identifier] = dict(zip(METRICS, actual))

    draws = {identifier: {metric: np.empty(bootstrap_replicates) for metric in METRICS}
             for identifier in MODEL_IDS}
    for start in range(0, bootstrap_replicates, BOOTSTRAP_CHUNK):
        end = min(start + BOOTSTRAP_CHUNK, bootstrap_replicates)
        # The expansion is temporary and bounded by one chunk. Parents in the
        # same scene share one cluster weight in every draw and for every model.
        frame_weights = cluster_weights[start:end, groups]
        for identifier in MODEL_IDS:
            result = weighted_rank_metrics(labels, scores[identifier], frame_weights)
            draws[identifier]["frame_roc_auc"][start:end] = result["video_roc_auc"]
            draws[identifier]["frame_average_precision"][start:end] = result["average_precision"]
            for index in (0, 17, 99):
                if start <= index < end:
                    weights = frame_weights[index - start]
                    expected = (roc_auc_score(labels, scores[identifier], sample_weight=weights),
                                average_precision_score(labels, scores[identifier], sample_weight=weights))
                    actual = (result["video_roc_auc"][index - start],
                              result["average_precision"][index - start])
                    if not np.allclose(actual, expected, rtol=0, atol=1e-12):
                        raise ValueError("Independent weighted rank-metric crosscheck failed.")
                    crosschecks += 2

    arm_summary = {arm: {metric: _summary([per_model[f"s{seed}-{arm}"][metric] for seed in SEEDS])
                         for metric in METRICS} for arm in ("B", "D")}
    contrasts, contrast_draws = {}, {}
    for metric in METRICS:
        values = [per_model[f"s{seed}-D"][metric] - per_model[f"s{seed}-B"][metric]
                  for seed in SEEDS]
        distribution = np.mean(np.stack([draws[f"s{seed}-D"][metric] - draws[f"s{seed}-B"][metric]
                                          for seed in SEEDS]), axis=0)
        interval = np.quantile(distribution, [.025, .975], method="linear")
        contrast_draws[metric] = distribution.tolist()
        contrasts[metric] = {**_summary(values),
            "per_seed_D_minus_B": {str(seed): float(value) for seed, value in zip(SEEDS, values)},
            "conditional_cluster_95_percentile_interval": interval.tolist(),
            "interval_includes_zero": bool(interval[0] <= 0 <= interval[1])}

    bootstrap = {**draw_metadata, "unit": "whole_declared_cluster",
        "distinct_clusters": len(cluster_ids),
        "same_cluster_draws_for_all_six_models": True,
        "all_parents_and_native_frames_in_each_drawn_cluster_retained": True,
        "seeds_resampled": False, "frames_resampled_individually": False,
        "independent_sklearn_crosschecks": crosschecks,
        "conditional_on_fitted_models_and_two_class_draws": True,
        "confidence_level": .95, "percentile_method": "linear",
        "multiplicity_adjustment": "none; descriptive conditional intervals"}
    statistics = {"purpose": "predeclared_pooled_temporal_source_transfer_cluster_metrics",
        "distinct_parent_clips": len(records), "original_frames": len(labels),
        "normal_frames": int((labels == 0).sum()), "anomalous_frames": int(labels.sum()),
        "primary_endpoint": "pooled_original_frame_ROC_AUC",
        "primary_contrast": "mean_matched_seed_D_minus_B_frame_roc_auc",
        "secondary_endpoint": "pooled_original_frame_average_precision",
        "training_seeds": list(SEEDS), "per_model": per_model,
        "arm_summary": arm_summary, "matched_contrasts": contrasts,
        "bootstrap": bootstrap, "score_normalization_performed": False,
        "score_ensemble_performed": False, "threshold_fitting_performed": False,
        "pixel_localization_metric": False,
        "limits": [
            "Conditional intervals hold the three fitted source seeds fixed; seed-effect sample SD is reported separately.",
            "Whole declared clusters preserve known within-cluster dependence but cannot establish recording independence.",
            "Average precision depends on anomaly prevalence; sparse source-bag and dense target-frame protocols differ.",
            "Source-target footage overlap independence must be audited separately."]}
    artifact = {"purpose": "shared_cluster_bootstrap_reproduction_artifact",
        "bootstrap": dict(bootstrap),
        "cluster_by_clip": {row["sample_id"]: cluster_by_clip[row["sample_id"]] for row in records},
        "cluster_multiplicities": cluster_weights.tolist(),
        "metric_draws_by_model": {identifier: {metric: values.tolist() for metric, values in model.items()}
                                  for identifier, model in draws.items()},
        "equal_weight_seed_mean_D_minus_B_draws": contrast_draws}
    return statistics, artifact
