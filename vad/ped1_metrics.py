"""Separately versioned Ped1 observed-support temporal scoring contract.

No files are opened here. A locked caller supplies *complete* native predictions
and targets after independently replaying sealed predictions. Selection is by
original native indices: position Test017/142 is never deleted or renumbered.
The two predeclared support views are always returned together.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import numpy as np

from .external_cluster_metrics import (
    MODEL_IDS, SEEDS, MAX_BOOTSTRAP_ATTEMPTS,
    evaluate_paired_models as evaluate_cluster_models,
)
from .ped1_native import INPUT_FIELDS, OPTIONAL_INPUT_FIELDS

TEST_IDS = tuple(f"Test{index:03d}" for index in range(1, 37))
NATIVE_FRAMES = 200
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261022
PRIMARY_VIEW = "primary_observed_7199"
SENSITIVITY_VIEW = "clean_clip_7000"


def _native_records(records):
    if (isinstance(records, (str, bytes)) or not isinstance(records, Sequence)
            or len(records) != len(TEST_IDS)):
        raise ValueError("Require all 36 canonical Ped1 test input records.")
    for row, identifier in zip(records, TEST_IDS, strict=True):
        if (not isinstance(row, Mapping)
                or set(row) - INPUT_FIELDS - OPTIONAL_INPUT_FIELDS
                or INPUT_FIELDS - set(row)
                or row.get("sample_id") != identifier or row.get("source_split") != "test"
                or type(row.get("frame_count")) is not int or row["frame_count"] != NATIVE_FRAMES
                or type(row.get("width")) is not int or row["width"] != 238
                or type(row.get("height")) is not int or row["height"] != 158):
            raise ValueError("Require sanitized canonical test order, 200 positions and native 238x158 geometry.")
        native = list(range(1, NATIVE_FRAMES + 1))
        expected_source, expected_observed = native.copy(), [True] * NATIVE_FRAMES
        if identifier == "Test017":
            expected_source[141], expected_observed[141] = 141, False
        for field, expected, kind in (
                ("frame_indices", native, int),
                ("input_frame_indices", expected_source, int),
                ("input_observed_frame_mask", expected_observed, bool),
                ("endpoint_frame_mask", expected_observed, bool)):
            values = row[field]
            if (not isinstance(values, list) or len(values) != NATIVE_FRAMES
                    or any(type(value) is not kind for value in values) or values != expected):
                raise ValueError("Native indices and endpoint masks must retain only the declared Test017/142 exclusion.")
        if (not isinstance(row["frame_paths"], list) or len(row["frame_paths"]) != NATIVE_FRAMES
                or any(not isinstance(path, str) for path in row["frame_paths"])):
            raise ValueError("All native input paths must remain declared in sanitized records.")
    return records


def support_contract(records, cluster_by_clip):
    """Validate input metadata only and return both fixed native support views.

    The declared content-component map comes from the separately audited input
    package; this function cannot establish unknown recording independence.
    It opens no input or reference files and does not infer labels.
    """
    _native_records(records)
    if (not isinstance(cluster_by_clip, Mapping) or set(cluster_by_clip) != set(TEST_IDS)
            or any(not isinstance(value, str) or not value.strip() for value in cluster_by_clip.values())):
        raise ValueError("Every canonical parent needs one explicit declared content-component ID.")
    views = {}
    for name in (PRIMARY_VIEW, SENSITIVITY_VIEW):
        parents = [identifier for identifier in TEST_IDS
                   if name != SENSITIVITY_VIEW or identifier != "Test017"]
        masks = {row["sample_id"]: list(row["endpoint_frame_mask"])
                 for row in records if row["sample_id"] in parents}
        groups = {identifier: cluster_by_clip[identifier] for identifier in parents}
        if len(set(groups.values())) < 2:
            raise ValueError("Each support view requires at least two declared content components.")
        views[name] = {
            "parent_ids": parents,
            "parent_count": len(parents),
            "eligible_native_positions": sum(sum(values) for values in masks.values()),
            "native_endpoint_masks_by_parent": masks,
            "native_indices_by_parent": {
                identifier: [index for index, include in enumerate(masks[identifier], 1) if include]
                for identifier in parents},
            "cluster_by_clip": groups,
            "distinct_content_components": len(set(groups.values())),
            "excluded_positions": ([["Test017", 142]] if name == PRIMARY_VIEW
                                   else [["Test017", index] for index in range(1, 201)]),
        }
    if (views[PRIMARY_VIEW]["eligible_native_positions"] != 7199
            or views[SENSITIVITY_VIEW]["eligible_native_positions"] != 7000):
        raise ValueError("Predeclared Ped1 support counts changed.")
    return {"schema_version": "ped1_observed_support_v1", "complete_native_positions": 7200,
            "primary_view": PRIMARY_VIEW, "sensitivity_view": SENSITIVITY_VIEW, "views": views,
            "imputation_influence_note": "Test017 observed positions129..152 can share windows with imputed142.",
            "no_reference_values_opened": True, "no_native_positions_renumbered": True}


def _vectors(predictions_by_model, labels_by_clip):
    if (not isinstance(predictions_by_model, Mapping)
            or set(predictions_by_model) != set(MODEL_IDS)):
        raise ValueError("All six fixed B/D source models and no replacement are required.")
    if not isinstance(labels_by_clip, Mapping) or set(labels_by_clip) != set(TEST_IDS):
        raise ValueError("Targets must cover every one of 36 full native timelines.")
    targets, predictions = {}, {}
    for identifier in TEST_IDS:
        raw = np.asarray(labels_by_clip[identifier])
        if (raw.shape != (NATIVE_FRAMES,) or raw.dtype.kind not in "biu"
                or not np.isin(raw, [0, 1]).all()):
            raise ValueError("Targets must be full200 binary integer/Boolean native arrays before endpoint selection.")
        targets[identifier] = raw.astype(np.int64, copy=True)
    for model in MODEL_IDS:
        rows = predictions_by_model[model]
        if not isinstance(rows, Mapping) or set(rows) != set(TEST_IDS):
            raise ValueError("Every model must provide every complete200-position parent, including excluded positions.")
        predictions[model] = {}
        for identifier in TEST_IDS:
            values = np.asarray(rows[identifier])
            if (values.shape != (NATIVE_FRAMES,) or values.dtype != np.dtype("float64")
                    or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any()):
                raise ValueError("Require full200 float64 finite fused probabilities in [0,1] before endpoint selection.")
            predictions[model][identifier] = values.copy()
    return predictions, targets


def evaluate_paired_models(records, predictions_by_model, labels_by_clip, cluster_by_clip,
                           *, bootstrap_replicates=BOOTSTRAP_REPLICATES,
                           bootstrap_seed=BOOTSTRAP_SEED,
                           max_attempts=MAX_BOOTSTRAP_ATTEMPTS):
    """Return both support-view statistics and flat NumPy reproduction arrays.

    Defaults are the frozen10,000 replicates and seed20261022. Smaller explicit
    values exist solely for synthetic regression tests; production callers must
    bind the defaults in their lock. Every native value, even excluded142, must
    pass alignment/type/finite checks before any endpoint is calculated.
    """
    contract = support_contract(records, cluster_by_clip)
    predictions, targets = _vectors(predictions_by_model, labels_by_clip)
    results, arrays = {}, {}
    for name, view in contract["views"].items():
        parents = view["parent_ids"]
        selected_targets, selected_predictions = {}, {model: [] for model in MODEL_IDS}
        retained_native_keys = []
        compact_records = []
        for identifier in parents:
            mask = np.asarray(view["native_endpoint_masks_by_parent"][identifier], dtype=np.bool_)
            indices = np.flatnonzero(mask) + 1
            compact_records.append({"sample_id": identifier, "frame_count": len(indices)})
            selected_targets[identifier] = targets[identifier][mask]
            retained_native_keys.extend((identifier, int(index)) for index in indices)
            for model in MODEL_IDS:
                # Sequential positions exist only inside the proven generic
                # rank-metric helper. Artifacts explicitly bind the full native
                # key vector; no labels or scores move along the native timeline.
                selected_predictions[model].extend({"model_id": model, "sample_id": identifier,
                    "frame_index": index, "anomaly_score": float(score)}
                    for index, score in enumerate(predictions[model][identifier][mask], 1))
        statistics, artifact = evaluate_cluster_models(
            compact_records, selected_predictions, selected_targets, view["cluster_by_clip"],
            bootstrap_replicates=bootstrap_replicates, bootstrap_seed=bootstrap_seed,
            max_attempts=max_attempts)
        statistics.update({"support_view": name, "native_support": view,
            "eligible_observed_frames": statistics.pop("original_frames"),
            "primary_endpoint": "pooled_observed_native_frame_ROC_AUC",
            "secondary_endpoint": "pooled_observed_native_frame_average_precision",
            "complete_prediction_timeline_positions_validated": 7200,
            "endpoint_selection_before_pooling": True,
            "native_indices_retained_in_artifact": True,
            "is_sensitivity_view": name == SENSITIVITY_VIEW})
        statistics["bootstrap"]["all_parents_and_native_frames_in_each_drawn_cluster_retained"] = False
        statistics["bootstrap"]["all_eligible_observed_positions_of_each_drawn_cluster_retained"] = True
        results[name] = statistics
        prefix = name + "__"
        arrays[prefix + "native_parent_id"] = np.asarray([key[0] for key in retained_native_keys], dtype="U7")
        arrays[prefix + "native_frame_index"] = np.asarray([key[1] for key in retained_native_keys], dtype=np.uint32)
        arrays[prefix + "cluster_multiplicities"] = np.asarray(artifact["cluster_multiplicities"], dtype=np.uint16)
        cluster_ids = statistics["bootstrap"]["cluster_ids_in_canonical_first_occurrence_order"]
        arrays[prefix + "cluster_ids"] = np.asarray(cluster_ids,
            dtype=f"U{max(map(len, cluster_ids))}")
        for model, draws in artifact["metric_draws_by_model"].items():
            for metric, values in draws.items():
                arrays[prefix + model + "__" + metric] = np.asarray(values, dtype=np.float64)
        for metric, values in artifact["equal_weight_seed_mean_D_minus_B_draws"].items():
            arrays[prefix + "equal_weight_seed_mean_D_minus_B__" + metric] = np.asarray(values, dtype=np.float64)
    return {"schema_version": "ped1_observed_metrics_v1", "purpose": "supplementary_Ped1_source_transfer",
            "support_contract": contract, "training_seeds": list(SEEDS), "model_ids": list(MODEL_IDS),
            "views": results, "support_views_always_reported_together": True,
            "support_view_selection_by_result_forbidden": True,
            "limits": ["Ped1 shares the already observed UCSD benchmark family with Ped2.",
                       "Conditional component intervals fix all six fitted source models; no training-seed resampling.",
                       "Known content grouping does not certify unknown recording or camera independence."]}, arrays
