"""Pure all-native-frame UBnormal ROC/AP with exact paired cluster draws.

No file or annotation access. The caller must seal and independently audit all
predictions and validate the complete reference population before calling this
module. Only the generic exact-score sufficient-count builder is reused from
XD; no legacy length, endpoint, reference or population rule is called.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from vad.xd_metrics import build_ranked_cluster_counts

SEEDS = (42, 43, 44)
MODEL_IDS = tuple(f"s{seed}-{arm}" for seed in SEEDS for arm in ("B", "D"))
ENDPOINTS = ("frame_roc_auc", "frame_average_precision")
MAX_ATTEMPTS = 1_000_000


def canonical_data(records, labels_by_parent, cluster_by_parent):
    if (not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records
            or not isinstance(labels_by_parent, Mapping) or not isinstance(cluster_by_parent, Mapping)):
        raise ValueError("Require canonical parents and complete labels/component mappings.")
    identifiers = []
    for row in records:
        if (not isinstance(row, Mapping) or not isinstance(row.get("sample_id"), str)
                or not row["sample_id"].strip() or type(row.get("frame_count")) is not int
                or row["frame_count"] < 1):
            raise ValueError("Every parent needs a nonempty ID and positive integer native N.")
        identifiers.append(row["sample_id"])
    if (len(set(identifiers)) != len(identifiers) or set(identifiers) != set(labels_by_parent)
            or set(identifiers) != set(cluster_by_parent)):
        raise ValueError("Parent, reference and declared component memberships must match exactly.")
    cluster_ids, cluster_index, labels, groups = [], {}, [], []
    for row in records:
        sample, count = row["sample_id"], row["frame_count"]
        cluster = cluster_by_parent[sample]
        if not isinstance(cluster, str) or not cluster.strip():
            raise ValueError("Every parent needs one nonempty prospective component ID.")
        if cluster not in cluster_index:
            cluster_index[cluster] = len(cluster_ids)
            cluster_ids.append(cluster)
        values = np.asarray(labels_by_parent[sample])
        if (values.shape != (count,) or values.dtype.kind not in "biu"
                or not np.isin(values, (0, 1)).all()):
            raise ValueError("References must cover every native position with binary integers.")
        labels.append(values.astype(np.uint8, copy=False))
        groups.append(np.full(count, cluster_index[cluster], dtype=np.int32))
    if len(cluster_ids) < 2:
        raise ValueError("At least two prospective whole components are required.")
    labels, groups = np.concatenate(labels), np.concatenate(groups)
    if np.unique(labels).size != 2:
        raise ValueError("The complete pooled support must contain both frame classes.")
    return labels, groups, cluster_ids


def aligned_scores(records, predictions):
    if not isinstance(predictions, Mapping) or set(predictions) != {row["sample_id"] for row in records}:
        raise ValueError("Predictions must uniquely cover the exact parent population.")
    result = []
    for row in records:
        values = np.asarray(predictions[row["sample_id"]])
        if (values.shape != (row["frame_count"],) or values.dtype != np.dtype("float64")
                or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()):
            raise ValueError("Every native position requires its unmodified finite F64 probability.")
        result.append(values)
    return np.concatenate(result)


def draw_multiplicities(labels, groups, cluster_ids, replicates=10000, seed=20261022,
                        max_attempts=MAX_ATTEMPTS):
    if (type(replicates) is not int or replicates < 2 or type(seed) is not int or seed < 0
            or type(max_attempts) is not int or not replicates <= max_attempts <= MAX_ATTEMPTS):
        raise ValueError("Require >=2 draws, a nonnegative seed and a bounded attempt limit.")
    count = len(cluster_ids)
    positive = np.bincount(groups, weights=labels, minlength=count).astype(np.int64)
    negative = np.bincount(groups, weights=1 - labels, minlength=count).astype(np.int64)
    rng = np.random.default_rng(seed)
    blocks, accepted, attempts, rejected = [], 0, 0, 0
    while accepted < replicates:
        remaining = max_attempts - attempts
        if not remaining:
            raise ValueError(f"Exhausted two-class bootstrap limit: accepted={accepted}, rejected={rejected}.")
        size = min(replicates - accepted, remaining, 16384)
        weights = rng.multinomial(count, np.full(count, 1 / count), size=size)
        valid = (weights @ positive > 0) & (weights @ negative > 0)
        blocks.append(weights[valid])
        accepted += int(valid.sum())
        rejected += int((~valid).sum())
        attempts += size
    return np.concatenate(blocks), {
        "cluster_ids_in_canonical_first_occurrence_order": list(cluster_ids),
        "replicates": replicates, "seed": seed, "attempts": attempts,
        "maximum_attempts": max_attempts, "rejected_single_class_draws": rejected,
        "generator": "numpy.random.Generator(PCG64)",
        "sampling": "G equally likely whole components drawn G times with replacement; multinomial multiplicities",
    }


def exact_weighted_metrics(prepared, multiplicities, chunk_size=4):
    """Integer exact-score ties; no score bins or draws-by-native-frame matrix."""
    weights = np.asarray(multiplicities)
    if (weights.ndim != 2 or not len(weights) or weights.shape[1] != prepared.cluster_count
            or weights.dtype.kind not in "iu" or (weights < 0).any()
            or type(chunk_size) is not int or chunk_size < 1):
        raise ValueError("Require nonnegative integer component multiplicities and positive chunk size.")
    if int(weights.max()) * prepared.frame_count > np.iinfo(np.int64).max:
        raise ValueError("Weighted frame counts would overflow int64.")
    result = np.empty((2, len(weights)), dtype=np.float64)
    for start in range(0, len(weights), chunk_size):
        end = min(start + chunk_size, len(weights))
        chunk = weights[start:end].astype(np.int64, copy=False).T
        positive, negative = prepared.positive @ chunk, prepared.negative @ chunk
        for column in range(end - start):
            delta_tp, delta_fp = positive[:, column], negative[:, column]
            tp, fp = np.cumsum(delta_tp, dtype=np.int64), np.cumsum(delta_fp, dtype=np.int64)
            total_positive, total_negative = int(tp[-1]), int(fp[-1])
            if not total_positive or not total_negative:
                raise ValueError("Each scored draw must contain both pooled reference classes.")
            precision = np.ones(len(tp), dtype=np.float64)
            np.divide(tp, tp + fp, out=precision, where=(tp + fp) > 0)
            result[0, start + column] = (
                np.einsum("i,i->", delta_fp, tp.astype(np.float64) - delta_tp * .5, optimize=False)
                / (float(total_positive) * total_negative))
            result[1, start + column] = np.einsum("i,i->", delta_tp, precision, optimize=False) / total_positive
    return result


def _summary(values):
    return {"equal_weight_mean": float(np.mean(values)),
            "sample_SD_across_source_seeds": float(np.std(values, ddof=1)),
            "values_in_seed_order": [float(value) for value in values]}


def evaluate_paired_models(records, predictions_by_model, labels_by_parent, cluster_by_parent,
                           bootstrap_replicates=10000, bootstrap_seed=20261022,
                           max_attempts=MAX_ATTEMPTS, bootstrap_chunk_size=4):
    if not isinstance(predictions_by_model, Mapping) or set(predictions_by_model) != set(MODEL_IDS):
        raise ValueError("All six predeclared B/D models and no replacements are required.")
    labels, groups, clusters = canonical_data(records, labels_by_parent, cluster_by_parent)
    # Validate every model and parent before any metric is calculated.
    scores = {model: aligned_scores(records, predictions_by_model[model]) for model in MODEL_IDS}
    weights, draw_metadata = draw_multiplicities(labels, groups, clusters, bootstrap_replicates,
                                                bootstrap_seed, max_attempts)
    draws = np.empty((6, 2, bootstrap_replicates), dtype=np.float64)
    points, checks = {}, []
    representative = sorted({0, min(17, bootstrap_replicates - 1), min(99, bootstrap_replicates - 1)})
    for model_index, model in enumerate(MODEL_IDS):
        prepared = build_ranked_cluster_counts(labels, scores[model], groups, len(clusters))
        unit = np.ones((1, len(clusters)), dtype=np.int64)
        point = exact_weighted_metrics(prepared, unit, bootstrap_chunk_size)[:, 0]
        expected = np.asarray([roc_auc_score(labels, scores[model]),
                               average_precision_score(labels, scores[model])])
        if not np.allclose(point, expected, rtol=0, atol=1e-12):
            raise ValueError("Unweighted sklearn crosscheck failed.")
        points[model] = dict(zip(ENDPOINTS, map(float, point)))
        draws[model_index] = exact_weighted_metrics(prepared, weights, bootstrap_chunk_size)
        checks.append({"model_id": model, "draw": "point", "maximum_absolute_difference":
                       float(np.max(np.abs(point - expected)))})
        for index in representative:
            frame_weights = weights[index, groups]
            expected = np.asarray([roc_auc_score(labels, scores[model], sample_weight=frame_weights),
                average_precision_score(labels, scores[model], sample_weight=frame_weights)])
            actual = draws[model_index, :, index]
            if not np.allclose(actual, expected, rtol=0, atol=1e-12):
                raise ValueError("Integer weighted sklearn crosscheck failed.")
            checks.append({"model_id": model, "draw": index, "maximum_absolute_difference":
                           float(np.max(np.abs(actual - expected)))})
    effects = np.mean(draws[1::2] - draws[::2], axis=0)
    contrasts = {}
    for endpoint_index, endpoint in enumerate(ENDPOINTS):
        values = [points[f"s{seed}-D"][endpoint] - points[f"s{seed}-B"][endpoint] for seed in SEEDS]
        interval = np.quantile(effects[endpoint_index], (.025, .975), method="linear")
        contrasts[endpoint] = {**_summary(values),
            "per_seed_D_minus_B": dict(zip(map(str, SEEDS), map(float, values))),
            "conditional_cluster_95_percentile_interval": interval.tolist(),
            "interval_includes_zero": bool(interval[0] <= 0 <= interval[1])}
    bootstrap = {**draw_metadata, "unit": "whole_declared_scene_exact_content_component",
        "distinct_clusters": len(clusters), "same_draws_for_all_six_models_and_both_endpoints": True,
        "all_parents_and_all_native_frames_retained": True,
        "integer_exact_tie_sufficient_counts": True, "score_bins_or_rank_approximation": False,
        "seeds_resampled": False, "frames_resampled_individually": False,
        "conditional_on_fitted_models_and_two_class_draws": True,
        "confidence_level": .95, "percentile_method": "linear",
        "multiplicity_adjustment": "none; sequential exploratory results",
        "sklearn_crosschecks": checks, "bootstrap_chunk_size": bootstrap_chunk_size}
    statistics = {"purpose": "UBnormal_frozen_source_all_native_frame_ROC_AP_transfer",
        "distinct_parent_videos": len(records), "native_frames": len(labels),
        "normal_frames": int((labels == 0).sum()), "anomalous_frames": int(labels.sum()),
        "observed_anomaly_prevalence": float(np.mean(labels)),
        "primary_endpoint": "pooled_all_native_frame_ROC_AUC",
        "primary_contrast": "equal_weight_mean_matched_seed_D_minus_B_frame_roc_auc",
        "secondary_endpoint": "pooled_all_native_frame_sklearn_average_precision",
        "training_seeds": list(SEEDS), "per_model": points,
        "arm_summary": {arm: {endpoint: _summary([points[f"s{seed}-{arm}"][endpoint] for seed in SEEDS])
                               for endpoint in ENDPOINTS} for arm in ("B", "D")},
        "matched_contrasts": contrasts, "bootstrap": bootstrap,
        "score_normalization_performed": False, "score_inversion_performed": False,
        "score_ensemble_performed": False, "threshold_fitting_performed": False,
        "pixel_localization_metric": False, "artificial_class_endpoints_added": False,
        "limitations": ["Conditional intervals hold all three fitted source seeds fixed; seed SD is separate.",
            "Whole scene/content components cannot establish recording or pretraining independence.",
            "This fixed-source transfer is not the native supervised UBnormal benchmark.",
            "Prior sequential external results and historical test annotation integrity access are disclosed separately."]}
    artifact = {"metadata": {"purpose": "UBnormal_shared_cluster_bootstrap_reproduction_artifact",
        "model_ids": list(MODEL_IDS), "endpoints": list(ENDPOINTS), "bootstrap": bootstrap,
        "cluster_by_parent": {row["sample_id"]: cluster_by_parent[row["sample_id"]] for row in records}},
        "cluster_multiplicities": weights,
        "metric_draws_by_model": draws,
        "equal_weight_seed_mean_D_minus_B_draws": effects}
    return statistics, artifact
