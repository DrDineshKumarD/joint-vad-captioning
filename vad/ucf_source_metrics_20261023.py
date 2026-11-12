"""Fixed-model source video metrics with one shared stratified component draw.

No file access occurs here. The caller must first seal all twelve model streams
and independently audit them, then validate references against frozen inputs.
The two membership views are always evaluated together and are not independent
replications. Bootstrap intervals condition on these twelve fitted models.
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Mapping

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

SEEDS = (42, 43, 44)
VARIANTS = tuple("ABCD")
MODEL_IDS = tuple(f"s{seed}-{arm}" for seed in SEEDS for arm in VARIANTS)
VIEWS = ("official_290", "unique_content_289")
METRICS = ("video_roc_auc", "average_precision", "recall", "false_positive_rate",
           "standardized_partial_roc_auc_max_fpr_0_1")
CONTRASTS = {"D_minus_B": ("D", "B"), "C_minus_A": ("C", "A"),
             "B_minus_A": ("B", "A"), "D_minus_C": ("D", "C")}
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261023
MAX_FPR = 0.1


def _finite(value, name, *, probability=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or (probability and not 0 <= value <= 1)):
        raise ValueError(f"{name} must be a finite real" + (" probability." if probability else "."))
    return float(value)


def canonical_membership(official_ids, unique_ids, content_groups):
    """Validate exact one-per-component sensitivity membership without targets."""
    official, unique = list(official_ids), list(unique_ids)
    if (not official or any(not isinstance(x, str) or not x.strip() for x in official)
            or any(not isinstance(x, str) or not x.strip() for x in unique)
            or len(set(official)) != len(official) or len(set(unique)) != len(unique)
            or not unique or not set(unique) <= set(official)
            or not isinstance(content_groups, Mapping) or set(content_groups) != set(official)
            or any(not isinstance(x, str) or not x.strip() for x in content_groups.values())):
        raise ValueError("Unique official/retained IDs and one frozen group per official ID are required.")
    groups = list(dict.fromkeys(content_groups[x] for x in official))
    if len(set(content_groups[x] for x in unique)) != len(unique) or len(unique) != len(groups):
        raise ValueError("The sensitivity view must retain exactly one existing member per content component.")
    return official, unique, groups


def strict_reference_join(official_ids, unique_ids, content_groups, reference_rows):
    """Strict one-to-one label join; no float/string/Boolean label coercion."""
    official, unique, groups = canonical_membership(official_ids, unique_ids, content_groups)
    if not isinstance(reference_rows, (list, tuple)) or len(reference_rows) != len(official):
        raise ValueError("Reference membership must equal complete official membership.")
    by_id = {}
    group_labels = {}
    for row in reference_rows:
        if not isinstance(row, dict):
            raise ValueError("Every reference must be a record.")
        identifier = row.get("sample_id")
        if identifier not in content_groups or identifier in by_id:
            raise ValueError("Duplicate or unexpected reference ID.")
        label = row.get("binary_label")
        if type(label) is not int or label not in (0, 1) or row.get("split") != "test":
            raise ValueError("Every reference requires split=test and a literal binary integer label.")
        group = content_groups[identifier]
        if row.get("content_group") != group:
            raise ValueError("Reference content component differs from frozen metadata.")
        if group in group_labels and group_labels[group] != label:
            raise ValueError("An exact-content component contains contradictory reference classes.")
        group_labels[group] = label
        by_id[identifier] = label
    if set(by_id) != set(official) or set(group_labels) != set(groups):
        raise ValueError("References do not provide complete one-to-one official membership.")
    for ids in (official, unique):
        if set(by_id[x] for x in ids) != {0, 1}:
            raise ValueError("Both reference classes are required in both declared views.")
    return by_id


def draw_component_multiplicities(group_labels, *, replicates=BOOTSTRAP_REPLICATES,
                                  seed=BOOTSTRAP_SEED):
    """Multinomial samples within class, class0 then class1, one PCG64 stream."""
    labels = np.asarray(group_labels)
    if (labels.ndim != 1 or labels.dtype.kind not in "iu" or set(labels.tolist()) != {0, 1}
            or type(replicates) is not int or replicates < 2 or type(seed) is not int or seed < 0):
        raise ValueError("Need two-class integer component labels and valid bootstrap count/seed.")
    rng = np.random.default_rng(seed)
    weights = np.zeros((replicates, len(labels)), dtype=np.int64)
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        weights[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)),
                                             size=replicates)
    return weights


def weighted_metrics(labels, scores, weights, threshold):
    """Vectorized tied-score metrics matching sklearn, including its partial AUC.

    Rows of weights are whole-video multiplicities, not normalized probabilities.
    Strict threshold comparison is fixed here and is never fitted to targets.
    """
    y = np.asarray(labels)
    s = np.asarray(scores)
    w = np.asarray(weights)
    threshold = _finite(threshold, "Fixed validation threshold", probability=True)
    if (y.ndim != 1 or len(y) == 0 or y.dtype.kind not in "iu" or not np.isin(y, (0, 1)).all()
            or s.shape != y.shape or s.dtype.kind not in "fiu" or not np.isfinite(s).all()
            or ((s < 0) | (s > 1)).any() or w.ndim != 2 or w.shape[1] != len(y)
            or w.dtype.kind not in "fiu" or not np.isfinite(w).all() or (w < 0).any()):
        raise ValueError("Require aligned binary integer labels, finite probabilities and nonnegative weights.")
    order = np.argsort(-s, kind="stable")
    sorted_s = s[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_s) != 0), len(s) - 1]
    positives = np.cumsum(w[:, order] * y[order], axis=1)[:, ends]
    negatives = np.cumsum(w[:, order] * (1 - y[order]), axis=1)[:, ends]
    p, n = positives[:, -1], negatives[:, -1]
    if (p <= 0).any() or (n <= 0).any():
        raise ValueError("Every metric draw requires both classes.")
    tp = np.c_[np.zeros(len(w)), positives]
    fp = np.c_[np.zeros(len(w)), negatives]
    tpr, fpr = tp / p[:, None], fp / n[:, None]
    delta_p = np.diff(tp, axis=1)
    precision = np.divide(positives, positives + negatives,
                          out=np.zeros_like(positives, dtype=np.float64),
                          where=(positives + negatives) != 0)
    ap = np.sum(delta_p / p[:, None] * precision, axis=1)
    dx, dy = np.diff(fpr, axis=1), np.diff(tpr, axis=1)
    roc = np.sum(dx * (tpr[:, 1:] + tpr[:, :-1]) / 2, axis=1)
    clipped_dx = np.minimum(dx, np.maximum(MAX_FPR - fpr[:, :-1], 0))
    slope = np.divide(dy, dx, out=np.zeros_like(dy), where=dx != 0)
    partial = np.sum(clipped_dx * (tpr[:, :-1] + slope * clipped_dx / 2), axis=1)
    minimum, maximum = MAX_FPR**2 / 2, MAX_FPR
    standardized = 0.5 * (1 + (partial - minimum) / (maximum - minimum))
    detected = s > threshold
    recall = (w @ (y * detected)) / p
    fpr_at_threshold = (w @ ((1 - y) * detected)) / n
    return dict(zip(METRICS, (roc, ap, recall, fpr_at_threshold, standardized), strict=True))


def _summary(values, draws):
    values = np.asarray(values, dtype=np.float64)
    low, high = np.quantile(draws, [.025, .975], method="linear")
    return {"equal_weight_mean": float(values.mean()),
            "sample_SD_across_source_seeds": float(values.std(ddof=1)),
            "values_in_seed_order": values.tolist(),
            "conditional_95_percentile_interval": [float(low), float(high)]}


def evaluate_models(official_ids, unique_ids, content_groups, predictions_by_model, labels_by_id,
                    thresholds_by_model, *, bootstrap_replicates=BOOTSTRAP_REPLICATES,
                    bootstrap_seed=BOOTSTRAP_SEED):
    """Return both fixed membership views plus flat, independently replayable arrays.

    Every input contract passes before computing a metric. The saved score is
    used as-is; visual scores/raw logits are checked separately by the archive
    auditor. This tests detector input fusion, not language auxiliary training.
    """
    official, unique, groups = canonical_membership(official_ids, unique_ids, content_groups)
    if not isinstance(labels_by_id, Mapping) or set(labels_by_id) != set(official):
        raise ValueError("All official literal integer targets are required before view selection.")
    references = [{"sample_id": x, "split": "test", "binary_label": labels_by_id[x],
                   "content_group": content_groups[x]} for x in official]
    labels = strict_reference_join(official, unique, content_groups, references)
    if (not isinstance(predictions_by_model, Mapping) or set(predictions_by_model) != set(MODEL_IDS)
            or not isinstance(thresholds_by_model, Mapping) or set(thresholds_by_model) != set(MODEL_IDS)):
        raise ValueError("All twelve fixed A/B/C/D seed models and fixed thresholds are required.")
    scores, thresholds = {}, {}
    for model in MODEL_IDS:
        rows = predictions_by_model[model]
        if not isinstance(rows, Mapping) or set(rows) != set(official):
            raise ValueError("Every model must cover complete official membership before metrics.")
        scores[model] = {x: _finite(rows[x], f"{model}/{x} score", probability=True) for x in official}
        thresholds[model] = _finite(thresholds_by_model[model], model + " threshold", probability=True)
    group_index = {group: index for index, group in enumerate(groups)}
    group_labels = [labels[next(x for x in official if content_groups[x] == group)] for group in groups]
    draws = draw_component_multiplicities(group_labels, replicates=bootstrap_replicates, seed=bootstrap_seed)
    arrays = {"component_ids": np.asarray(groups), "component_labels": np.asarray(group_labels, dtype=np.uint8),
              "component_multiplicities": draws.astype(np.uint16)}
    result = {"schema_version": "ucf_source_metrics_20261023_v1", "training_seeds": list(SEEDS),
              "model_ids": list(MODEL_IDS), "primary_view": VIEWS[0],
              "primary_metric": "video_roc_auc", "primary_contrast": "D_minus_B",
              "views_always_reported_together": True, "ensemble_predictions_used": False,
              "bootstrap": {"replicates": bootstrap_replicates, "seed": bootstrap_seed,
                  "generator": "numpy.random.Generator(PCG64)",
                  "sampling": "multinomial component counts within class0 then class1",
                  "shared_across_all_models_and_both_views": True,
                  "training_seeds_resampled": False, "multiplicity_adjustment": False,
                  "component_ids_in_first_official_occurrence_order": groups,
                  "class0_components": group_labels.count(0), "class1_components": group_labels.count(1)},
              "views": {}, "direct_sklearn_crosschecks": 0,
              "limits": ["Conditional intervals fix twelve fitted models and do not estimate a training-seed population.",
                         "Known exact-content components do not establish unknown recording or pretraining independence.",
                         "The 289 view is correlated sensitivity, not independent replication.",
                         "These sparse video endpoints do not reproduce dense UCF frame benchmarks.",
                         "The source test was previously observed; no pristine held-out confirmation claim."]}
    for view, identifiers in zip(VIEWS, (official, unique), strict=True):
        y = np.asarray([labels[x] for x in identifiers], dtype=np.int64)
        group_lookup = np.asarray([group_index[content_groups[x]] for x in identifiers])
        weights = draws[:, group_lookup]
        arrays[view + "__sample_ids"] = np.asarray(identifiers)
        arrays[view + "__labels"] = y.astype(np.uint8)
        arrays[view + "__component_index"] = group_lookup.astype(np.uint16)
        per_model, model_draws = {}, {}
        for model in MODEL_IDS:
            s = np.asarray([scores[model][x] for x in identifiers], dtype=np.float64)
            point = weighted_metrics(y, s, np.ones((1, len(y)), dtype=np.int64), thresholds[model])
            per_model[model] = {key: float(value[0]) for key, value in point.items()}
            per_model[model].update({"validation_threshold": thresholds[model], "threshold_comparator": ">"})
            computed = weighted_metrics(y, s, weights, thresholds[model])
            model_draws[model] = computed
            arrays[view + "__" + model + "__scores"] = s
            for metric, value in computed.items():
                arrays[view + "__" + model + "__" + metric] = value
            for index in (None, 0, min(17, bootstrap_replicates - 1), min(99, bootstrap_replicates - 1)):
                weight = np.ones(len(y)) if index is None else weights[index]
                actual = point if index is None else computed
                position = 0 if index is None else index
                expected = (roc_auc_score(y, s, sample_weight=weight),
                            average_precision_score(y, s, sample_weight=weight),
                            roc_auc_score(y, s, sample_weight=weight, max_fpr=MAX_FPR))
                observed = (actual[METRICS[0]][position], actual[METRICS[1]][position],
                            actual[METRICS[4]][position])
                if not np.allclose(expected, observed, rtol=0, atol=1e-12):
                    raise ValueError("Direct weighted/unweighted sklearn crosscheck failed.")
                result["direct_sklearn_crosschecks"] += 3
        summary = {}
        for arm in VARIANTS:
            summary[arm] = {}
            for metric in METRICS:
                values = [per_model[f"s{seed}-{arm}"][metric] for seed in SEEDS]
                distribution = np.mean([model_draws[f"s{seed}-{arm}"][metric] for seed in SEEDS], axis=0)
                summary[arm][metric] = _summary(values, distribution)
        contrasts = {}
        for name, (left, right) in CONTRASTS.items():
            contrasts[name] = {}
            for metric in METRICS:
                values = [per_model[f"s{seed}-{left}"][metric] - per_model[f"s{seed}-{right}"][metric]
                          for seed in SEEDS]
                distribution = np.mean([model_draws[f"s{seed}-{left}"][metric]
                                        - model_draws[f"s{seed}-{right}"][metric] for seed in SEEDS], axis=0)
                contrasts[name][metric] = _summary(values, distribution)
                contrasts[name][metric]["exploratory"] = not (view == VIEWS[0] and name == "D_minus_B"
                                                               and metric == "video_roc_auc")
                arrays[view + "__mean_paired_" + name + "__" + metric] = distribution
        result["views"][view] = {"parents": len(y), "content_components": len(set(group_lookup)),
                                 "anomaly_count": int(y.sum()), "normal_count": int((1 - y).sum()),
                                 "per_model": per_model, "variant_summary": summary,
                                 "paired_seed_contrasts": contrasts, "sensitivity": view == VIEWS[1]}
    return result, arrays
