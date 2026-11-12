"""Pure native-frame metrics for the fixed six-model RTFM follow-up.

This module opens no files and authenticates no prediction/target receipts.
The future scorer must pass its complete seal/replay gates before supplying
references here. Outputs are fractions; fitted-seed SDs are not confidence
intervals. No fitting, thresholds, smoothing, ensembles or resampling.
"""
import numpy as np

SETS = ("primary_terminal", "secondary_validation_selected")
SEEDS = (42, 43, 44)
MODEL_IDS = tuple(f"{role}_s{seed}" for role in SETS for seed in SEEDS)
METRICS = ("ROC_AUC", "average_precision")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vectors(labels, scores):
    require(isinstance(labels, np.ndarray) and labels.dtype == np.uint8
        and labels.ndim == 1 and len(labels) > 0
        and np.all((labels == 0) | (labels == 1)), "Complete binary uint8 references required")
    require(isinstance(scores, np.ndarray) and scores.dtype == np.float32
        and scores.shape == labels.shape and np.isfinite(scores).all()
        and np.all((scores >= 0) & (scores <= 1)), "Complete finite FP32 native probabilities required")


def native_metrics(labels, scores):
    """Tie-aware pooled ROC trapezoids and non-interpolated average precision."""
    vectors(labels, scores)
    positive = int(np.sum(labels, dtype=np.int64))
    negative = len(labels) - positive
    require(positive > 0 and negative > 0, "Both reference classes are required")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(scores) - 1]
    tp = np.cumsum(sorted_labels, dtype=np.int64)[ends]
    count = ends + 1
    fp = count - tp
    # Float64 trapezoids are evaluated only at complete equal-score groups.
    previous_tp = np.r_[0, tp[:-1]].astype(np.float64)
    delta_fp = np.diff(np.r_[0, fp]).astype(np.float64)
    roc = float(np.sum((previous_tp + tp) * delta_fp, dtype=np.float64)
        / (2.0 * positive * negative))
    increments = np.diff(np.r_[0, tp]).astype(np.float64)
    ap = float(np.sum((tp.astype(np.float64) / count) * increments, dtype=np.float64) / positive)
    require(0 <= roc <= 1 and 0 <= ap <= 1, "Invalid metric range")
    return {"ROC_AUC": roc, "average_precision": ap}


def summarize(per_model):
    require(isinstance(per_model, dict) and tuple(per_model) == MODEL_IDS,
        "All six ordered fixed checkpoints are required")
    output = {}
    for role in SETS:
        rows = [per_model[f"{role}_s{seed}"] for seed in SEEDS]
        require(all(isinstance(row, dict) and set(row) == set(METRICS) for row in rows),
            "Exact ROC-AUC and average-precision metric fields required")
        summary = {}
        for metric in METRICS:
            values = np.asarray([row[metric] for row in rows], dtype=np.float64)
            require(np.isfinite(values).all() and np.all((values >= 0) & (values <= 1)),
                "Per-seed metrics must be finite fractions")
            summary[metric] = {"mean": float(values.mean()),
                "sample_SD": float(values.std(ddof=1)), "seed_values": values.tolist()}
        output[role] = summary
    return output


def evaluate_views(parents, references, predictions, canonical_ids):
    """Compute the fixed official290 and canonical289 views on native support.

    Membership is supplied by the authenticated label-free input/canonical
    registries. This function adds fail-closed scientific support checks, not
    a substitute for a scorer's artifact or target-source authentication.
    """
    require(isinstance(parents, list) and len(parents) == 290, "Official290 parents required")
    ids = [row["sample_id"] for row in parents]
    require(len(set(ids)) == 290 and isinstance(references, dict) and list(references) == ids,
        "Complete ordered reference membership required")
    require(isinstance(predictions, dict) and tuple(predictions) == MODEL_IDS,
        "All six ordered model streams required")
    require(isinstance(canonical_ids, list) and len(canonical_ids) == len(set(canonical_ids)) == 289
        and set(canonical_ids) < set(ids)
        and canonical_ids == [sid for sid in ids if sid in set(canonical_ids)],
        "Frozen ordered canonical289 subset required")
    counts, groups = {}, {}
    for parent in parents:
        sid, n = parent["sample_id"], parent["native_frame_count"]
        require(type(n) is int and n > 0, "Positive native count required")
        require(parent["split"] == "test" and parent["content_group"] == "sha256:" + parent["raw_sha256"],
            "Exact raw-byte test content identity required")
        counts[sid] = n
        groups.setdefault(parent["content_group"], []).append(sid)
        labels = references[sid]
        require(isinstance(labels, np.ndarray) and labels.dtype == np.uint8 and labels.shape == (n,)
            and np.all((labels == 0) | (labels == 1)), "Native reference support differs")
    require(sum(counts.values()) == 1111808 and sum(counts[s] for s in canonical_ids) == 1110658
        and len(groups) == 289, "Frozen native frame/component totals differ")
    require({parents[ids.index(s)]["content_group"] for s in canonical_ids} == set(groups),
        "Canonical view must retain exactly one member of every exact-content group")
    for model in MODEL_IDS:
        require(isinstance(predictions[model], dict) and list(predictions[model]) == ids,
            "Complete ordered parent predictions required")
        for sid in ids:
            vectors(references[sid], predictions[model][sid])
    for members in groups.values():
        for sid in members[1:]:
            original = members[0]
            require(np.array_equal(references[original], references[sid])
                and all(np.array_equal(predictions[model][original], predictions[model][sid]) for model in MODEL_IDS),
                "Exact-content aliases have different native references or predictions")
    output = {}
    for view, members in (("official_290", ids), ("canonical_289", canonical_ids)):
        labels = np.concatenate([references[sid] for sid in members])
        per_model = {model: native_metrics(labels, np.concatenate([predictions[model][sid] for sid in members]))
            for model in MODEL_IDS}
        output[view] = {"parents": len(members), "native_frames": len(labels),
            "positive_frames": int(labels.sum()), "negative_frames": int(len(labels) - labels.sum()),
            "per_model": per_model, "model_sets": summarize(per_model)}
    return {"metric_units": "fraction", "summary": "equal_weight_mean_and_sample_SD_of_three_fitted_seeds",
        "confidence_intervals_computed": False, "significance_tests_computed": False,
        "probability_ensembles_computed": False, "views": output}
