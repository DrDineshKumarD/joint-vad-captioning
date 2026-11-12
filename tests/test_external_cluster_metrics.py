"""Synthetic independent checks for paired native-frame cluster uncertainty.

No real videos, annotation values, checkpoints or prediction artifacts are read.
"""
from __future__ import annotations

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from vad.external_cluster_metrics import (
    MODEL_IDS, SEEDS, align_frame_predictions, draw_cluster_multiplicities,
    evaluate_paired_models,
)


def fixture():
    records = [{"sample_id": "p1", "frame_count": 3},
               {"sample_id": "p2", "frame_count": 2},
               {"sample_id": "p3", "frame_count": 3},
               {"sample_id": "p4", "frame_count": 2}]
    labels = {"p1": [0, 1, 1], "p2": [0, 1], "p3": [1, 0, 0], "p4": [0, 1]}
    clusters = {"p1": "scene02", "p2": "scene02", "p3": "scene01", "p4": "scene03"}
    rng = np.random.default_rng(781)
    predictions = {}
    for identifier in MODEL_IDS:
        # Coarse tied values exercise both within-class and cross-class ties.
        values = iter(rng.integers(1, 6, size=10) / 5)
        predictions[identifier] = [
            {"model_id": identifier, "sample_id": row["sample_id"],
             "frame_index": frame, "anomaly_score": float(next(values))}
            for row in records for frame in range(1, row["frame_count"] + 1)]
    return records, predictions, labels, clusters


def independent_expanded_metrics(labels, scores, frame_weights):
    """Literal repeated rows, pair counting, and threshold precision sums."""
    repeated = np.repeat(np.arange(len(labels)), frame_weights)
    target = labels[repeated]
    values = scores[repeated]
    positive, negative = values[target == 1], values[target == 0]
    wins = sum(float(p > n) + .5 * float(p == n) for p in positive for n in negative)
    auc = wins / (len(positive) * len(negative))
    ap = 0.0
    for threshold in sorted(set(values), reverse=True):
        at = values == threshold
        selected = values >= threshold
        ap += int(target[at].sum()) / len(positive) * int(target[selected].sum()) / int(selected.sum())
    return {"frame_roc_auc": auc, "frame_average_precision": ap}


class ExternalClusterAlignmentTests(unittest.TestCase):
    def test_native_order_scores_and_same_scene_group_indices_are_preserved(self):
        records, predictions, labels, clusters = fixture()
        target, scores, groups = align_frame_predictions(records, predictions["s42-B"], labels, clusters)
        np.testing.assert_array_equal(target, [0, 1, 1, 0, 1, 1, 0, 0, 0, 1])
        np.testing.assert_array_equal(scores, [row["anomaly_score"] for row in predictions["s42-B"]])
        np.testing.assert_array_equal(groups, [0, 0, 0, 0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(target.dtype, np.dtype("int64"))
        self.assertEqual(scores.dtype, np.dtype("float64"))

    def test_missing_extra_duplicate_reordered_and_foreign_predictions_fail(self):
        records, predictions, labels, clusters = fixture()
        rows = predictions["s42-B"]
        badrows = [rows[:-1], rows + [rows[-1]], [rows[1], rows[0], *rows[2:]],
                   [rows[0], rows[0], *rows[2:]]]
        for key, value in (("sample_id", "foreign"), ("frame_index", True),
                           ("frame_index", 1.0), ("frame_index", 0)):
            bad = copy.deepcopy(rows); bad[0][key] = value; badrows.append(bad)
        for bad in badrows:
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                align_frame_predictions(records, bad, labels, clusters)

    def test_scores_must_be_finite_nonboolean_probabilities(self):
        records, predictions, labels, clusters = fixture()
        for value in (float("nan"), float("inf"), float("-inf"), True,
                      np.bool_(False), -.01, 1.01, "0.4", None):
            bad = copy.deepcopy(predictions["s42-B"]); bad[0]["anomaly_score"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                align_frame_predictions(records, bad, labels, clusters)

    def test_reference_and_cluster_memberships_and_native_lengths_must_match(self):
        records, predictions, labels, clusters = fixture()
        for mapping in (labels, clusters):
            for changed in ({k: v for k, v in mapping.items() if k != "p2"},
                            {**mapping, "extra": mapping["p1"]}):
                target = changed if mapping is labels else labels
                grouping = changed if mapping is clusters else clusters
                with self.assertRaises(ValueError):
                    align_frame_predictions(records, predictions["s42-B"], target, grouping)
        for vector in ([0], [0, 1, 2], [0., 1., 1.], ["0", "1", "1"], [[0, 1, 1]]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                align_frame_predictions(records, predictions["s42-B"], {**labels, "p1": vector}, clusters)

    def test_bad_parent_counts_ids_clusters_and_single_class_pool_fail(self):
        records, predictions, labels, clusters = fixture()
        for key, value in (("frame_count", True), ("frame_count", 0),
                           ("frame_count", 3.0), ("sample_id", "")):
            bad = copy.deepcopy(records); bad[0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                align_frame_predictions(bad, predictions["s42-B"], labels, clusters)
        with self.assertRaises(ValueError):
            align_frame_predictions([records[0], records[0], *records[2:]], predictions["s42-B"], labels, clusters)
        for value in (None, "", " ", 2, []):
            with self.subTest(cluster=value), self.assertRaises(ValueError):
                align_frame_predictions(records, predictions["s42-B"], labels, {**clusters, "p1": value})
        for constant in (0, 1):
            bad = {row["sample_id"]: [constant] * row["frame_count"] for row in records}
            with self.assertRaises(ValueError):
                align_frame_predictions(records, predictions["s42-B"], bad, clusters)
        with self.assertRaises(ValueError):
            align_frame_predictions(records, predictions["s42-B"], labels, {key: "only" for key in clusters})


class ExternalClusterDrawTests(unittest.TestCase):
    def test_group_sampling_is_reproducible_unstratified_and_in_canonical_order(self):
        records, _, labels, clusters = fixture()
        actual, info = draw_cluster_multiplicities(records, labels, clusters, 40, 919)
        expected = np.random.default_rng(919).multinomial(3, np.full(3, 1 / 3), size=40)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(info["cluster_ids_in_canonical_first_occurrence_order"], ["scene02", "scene01", "scene03"])
        self.assertEqual(info["attempts"], 40)
        self.assertEqual(info["rejected_single_class_draws"], 0)
        np.testing.assert_array_equal(actual.sum(axis=1), np.full(40, 3))

    def test_single_class_draws_are_rejected_with_exact_attempt_accounting(self):
        records = [{"sample_id": "positive", "frame_count": 2}, {"sample_id": "negative", "frame_count": 3}]
        labels = {"positive": [1, 1], "negative": [0, 0, 0]}
        clusters = {"positive": "A", "negative": "B"}
        actual, info = draw_cluster_multiplicities(records, labels, clusters, 32, 71)
        rng = np.random.default_rng(71)
        accepted, rejected = [], 0
        while len(accepted) < 32:
            draw = rng.multinomial(2, [.5, .5])
            if draw[0] and draw[1]: accepted.append(draw)
            else: rejected += 1
        np.testing.assert_array_equal(actual, np.asarray(accepted))
        self.assertGreater(rejected, 0)
        self.assertEqual(info["rejected_single_class_draws"], rejected)
        self.assertEqual(info["attempts"], 32 + rejected)

    def test_attempt_bound_is_strict_and_fails_instead_of_returning_zero_metrics(self):
        records = [{"sample_id": "positive", "frame_count": 1}, {"sample_id": "negative", "frame_count": 1}]
        labels = {"positive": [1], "negative": [0]}; clusters = {"positive": "A", "negative": "B"}
        class InvalidOnlyRng:
            def multinomial(self, count, probability, size):
                self.last_size = size
                return np.tile([2, 0], (size, 1))
        rng = InvalidOnlyRng()
        with patch("vad.external_cluster_metrics.np.random.default_rng", return_value=rng):
            with self.assertRaisesRegex(ValueError, "within 3 attempts; accepted=0, rejected_single_class=3"):
                draw_cluster_multiplicities(records, labels, clusters, 2, 1, max_attempts=3)
        self.assertEqual(rng.last_size, 1)

    def test_invalid_replicate_seed_or_attempt_budget_fails(self):
        records, _, labels, clusters = fixture()
        for replicates, seed, maximum in ((1, 2, 100), (True, 2, 100), (2, True, 100),
                                          (2, -1, 100), (3, 2, 2), (2, 2, 1000001), (2, 2, True)):
            with self.subTest(values=(replicates, seed, maximum)), self.assertRaises(ValueError):
                draw_cluster_multiplicities(records, labels, clusters, replicates, seed, maximum)


class ExternalClusterMetricTests(unittest.TestCase):
    def test_all_points_seed_summaries_and_shared_scene_draws_match_literal_row_expansion(self):
        records, predictions, labels_by_clip, clusters = fixture()
        # Cross the fixed 256-draw processing boundary and check every draw.
        result, artifact = evaluate_paired_models(records, predictions, labels_by_clip, clusters,
                                                 bootstrap_replicates=300, bootstrap_seed=81)
        labels, _, groups = align_frame_predictions(records, predictions["s42-B"], labels_by_clip, clusters)
        weights = np.asarray(artifact["cluster_multiplicities"])
        expected_points = {}
        for identifier in MODEL_IDS:
            values = np.array([row["anomaly_score"] for row in predictions[identifier]])
            expected_points[identifier] = independent_expanded_metrics(labels, values, np.ones(len(labels), dtype=int))
            for metric, expected in expected_points[identifier].items():
                self.assertAlmostEqual(result["per_model"][identifier][metric], expected, places=14)
            for index, cluster_weights in enumerate(weights):
                # p1 and p2 must have identical weights despite being two parents.
                frame_weights = cluster_weights[groups]
                self.assertEqual(frame_weights[0], frame_weights[3])
                expected = independent_expanded_metrics(labels, values, frame_weights)
                for metric, value in expected.items():
                    self.assertAlmostEqual(artifact["metric_draws_by_model"][identifier][metric][index], value, places=14)
                    sklearn_value = (roc_auc_score(labels, values, sample_weight=frame_weights) if metric == "frame_roc_auc"
                                     else average_precision_score(labels, values, sample_weight=frame_weights))
                    self.assertAlmostEqual(value, sklearn_value, places=14)
        for metric in ("frame_roc_auc", "frame_average_precision"):
            differences = [expected_points[f"s{seed}-D"][metric] - expected_points[f"s{seed}-B"][metric] for seed in SEEDS]
            contrast = result["matched_contrasts"][metric]
            self.assertAlmostEqual(contrast["equal_weight_mean"], np.mean(differences), places=14)
            self.assertAlmostEqual(contrast["sample_SD_across_source_seeds"], np.std(differences, ddof=1), places=14)
            for seed, value in zip(SEEDS, differences):
                self.assertAlmostEqual(contrast["per_seed_D_minus_B"][str(seed)], value, places=14)
            distribution = np.mean([
                np.asarray(artifact["metric_draws_by_model"][f"s{seed}-D"][metric])
                - np.asarray(artifact["metric_draws_by_model"][f"s{seed}-B"][metric]) for seed in SEEDS], axis=0)
            np.testing.assert_allclose(artifact["equal_weight_seed_mean_D_minus_B_draws"][metric], distribution, rtol=0, atol=1e-14)
            np.testing.assert_allclose(contrast["conditional_cluster_95_percentile_interval"],
                                       np.quantile(distribution, [.025, .975], method="linear"), rtol=0, atol=1e-14)
            for arm in ("B", "D"):
                arm_values = [expected_points[f"s{seed}-{arm}"][metric] for seed in SEEDS]
                self.assertAlmostEqual(result["arm_summary"][arm][metric]["sample_SD_across_source_seeds"],
                                       np.std(arm_values, ddof=1), places=14)
        self.assertEqual(result["distinct_parent_clips"], 4)
        self.assertEqual(result["bootstrap"]["distinct_clusters"], 3)
        self.assertEqual(result["normal_frames"], 5)
        self.assertEqual(result["anomalous_frames"], 5)
        self.assertEqual(result["bootstrap"]["independent_sklearn_crosschecks"], 48)
        self.assertFalse(result["bootstrap"]["seeds_resampled"])
        self.assertFalse(result["bootstrap"]["frames_resampled_individually"])
        self.assertTrue(result["bootstrap"]["same_cluster_draws_for_all_six_models"])
        json.dumps((result, artifact), allow_nan=False)

    def test_artifact_is_compact_cluster_draws_not_a_frame_resampling_matrix(self):
        records, predictions, labels, clusters = fixture()
        result, artifact = evaluate_paired_models(records, predictions, labels, clusters, bootstrap_replicates=2)
        self.assertEqual(np.shape(artifact["cluster_multiplicities"]), (2, 3))
        self.assertNotIn("frame_weights", artifact)
        self.assertEqual(artifact["cluster_by_clip"], clusters)
        for key in ("score_normalization_performed", "score_ensemble_performed",
                    "threshold_fitting_performed", "pixel_localization_metric"):
            self.assertFalse(result[key])

    def test_identical_paired_predictions_have_zero_effect_and_zero_interval(self):
        records, predictions, labels, clusters = fixture()
        rows = predictions["s42-B"]
        for identifier in MODEL_IDS:
            predictions[identifier] = [dict(row, model_id=identifier) for row in rows]
        result, artifact = evaluate_paired_models(records, predictions, labels, clusters, bootstrap_replicates=32)
        for metric in ("frame_roc_auc", "frame_average_precision"):
            contrast = result["matched_contrasts"][metric]
            self.assertEqual(contrast["equal_weight_mean"], 0.)
            self.assertEqual(contrast["sample_SD_across_source_seeds"], 0.)
            self.assertEqual(contrast["conditional_cluster_95_percentile_interval"], [0., 0.])
            self.assertEqual(artifact["equal_weight_seed_mean_D_minus_B_draws"][metric], [0.] * 32)

    def test_exact_model_matrix_and_embedded_identity_are_enforced(self):
        records, predictions, labels, clusters = fixture()
        for bad in ({key: value for key, value in predictions.items() if key != "s43-D"},
                    {**predictions, "s42-V": predictions["s42-B"]}):
            with self.assertRaises(ValueError):
                evaluate_paired_models(records, bad, labels, clusters, bootstrap_replicates=2)
        predictions["s42-B"][0]["model_id"] = "s42-D"
        with self.assertRaises(ValueError):
            evaluate_paired_models(records, predictions, labels, clusters, bootstrap_replicates=2)

    def test_metrics_are_seed_mean_differences_not_ensemble_score_differences(self):
        records, predictions, labels_by_clip, clusters = fixture()
        result, _ = evaluate_paired_models(records, predictions, labels_by_clip, clusters, bootstrap_replicates=2)
        labels = np.concatenate([labels_by_clip[row["sample_id"]] for row in records])
        b = np.mean([[row["anomaly_score"] for row in predictions[f"s{seed}-B"]] for seed in SEEDS], axis=0)
        d = np.mean([[row["anomaly_score"] for row in predictions[f"s{seed}-D"]] for seed in SEEDS], axis=0)
        ensemble_difference = roc_auc_score(labels, d) - roc_auc_score(labels, b)
        self.assertNotAlmostEqual(result["matched_contrasts"]["frame_roc_auc"]["equal_weight_mean"], ensemble_difference)


if __name__ == "__main__":
    unittest.main()
