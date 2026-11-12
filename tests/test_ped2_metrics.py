"""Independent synthetic contracts for Ped2 temporal rank evaluation.

No dataset files, checkpoints, test frames, or real annotation values are read.
"""
from __future__ import annotations

import copy
import unittest

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from vad.ped2_metrics import (
    MODEL_IDS, SEEDS, align_frame_predictions, draw_clip_multiplicities,
    evaluate_paired_models,
)


def alignment_fixture():
    records = [
        {"sample_id": "Test001", "frame_count": 4},
        {"sample_id": "Test002", "frame_count": 3},
    ]
    labels = {"Test001": np.array([0, 1, 0, 1], dtype=np.int64),
              "Test002": np.array([1, 0, 1], dtype=np.int64)}
    scores = [.1, .6, .3, .8, .6, .1, .9]
    rows = []
    offset = 0
    for record in records:
        for frame in range(1, record["frame_count"] + 1):
            rows.append({"sample_id": record["sample_id"], "frame_index": frame,
                         "anomaly_score": scores[offset]})
            offset += 1
    return records, rows, labels


class Ped2PredictionAlignmentTests(unittest.TestCase):
    def test_alignment_preserves_native_frames_scores_and_clip_groups(self):
        records, rows, labels = alignment_fixture()
        actual_labels, scores, parents = align_frame_predictions(records, rows, labels)
        np.testing.assert_array_equal(actual_labels, [0, 1, 0, 1, 1, 0, 1])
        np.testing.assert_array_equal(scores, [.1, .6, .3, .8, .6, .1, .9])
        np.testing.assert_array_equal(parents, [0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(actual_labels.dtype, np.dtype("int64"))
        self.assertEqual(scores.dtype, np.dtype("float64"))
        self.assertEqual(parents.dtype, np.dtype("int64"))

    def test_missing_extra_duplicate_or_reordered_frame_predictions_fail(self):
        records, rows, labels = alignment_fixture()
        for changed in (rows[:-1], rows + [copy.deepcopy(rows[-1])],
                        [rows[1], rows[0], *rows[2:]], rows[::-1]):
            with self.subTest(rows=changed), self.assertRaises(ValueError):
                align_frame_predictions(records, changed, labels)
        changed = copy.deepcopy(rows)
        changed[1]["frame_index"] = 1
        with self.assertRaises(ValueError):
            align_frame_predictions(records, changed, labels)

    def test_nonfinite_out_of_range_and_boolean_probabilities_fail(self):
        records, rows, labels = alignment_fixture()
        for value in (float("nan"), float("inf"), -0.01, 1.01, True):
            changed = copy.deepcopy(rows)
            changed[0]["anomaly_score"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                align_frame_predictions(records, changed, labels)

    def test_labels_must_cover_exact_native_clip_membership_and_lengths(self):
        records, rows, labels = alignment_fixture()
        invalid = [
            {"Test001": labels["Test001"]},
            {**labels, "Test003": np.array([0, 1])},
            {**labels, "Test002": np.array([0, 1])},
            {**labels, "Test002": np.array([0, 1, 2])},
        ]
        for targets in invalid:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                align_frame_predictions(records, rows, targets)

    def test_foreign_sample_and_noninteger_or_boolean_frame_indices_fail(self):
        records, rows, labels = alignment_fixture()
        for key, value in (("sample_id", "Test003"), ("frame_index", 1.0),
                           ("frame_index", True), ("frame_index", 0)):
            changed = copy.deepcopy(rows)
            changed[0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                align_frame_predictions(records, changed, labels)


class Ped2PairedTemporalMetricTests(unittest.TestCase):
    def fixture(self):
        records, rows, labels = alignment_fixture()
        predictions = {identifier: copy.deepcopy(rows) for identifier in MODEL_IDS}
        for row in predictions["s43-D"]:
            row["anomaly_score"] = 1.0 - row["anomaly_score"]
        # Both within-class and cross-class ties exercise stepwise AP and AUC.
        for row, score in zip(predictions["s44-D"], [.6, .6, .3, .8, .6, .1, .3]):
            row["anomaly_score"] = score
        return records, predictions, labels

    def test_every_seed_reports_pooled_raw_score_metrics_and_mean_paired_effect(self):
        records, predictions, labels_by_clip = self.fixture()
        result = evaluate_paired_models(records, predictions, labels_by_clip,
                                        bootstrap_replicates=64, bootstrap_seed=71)
        labels = np.concatenate(list(labels_by_clip.values()))
        expected = {}
        for identifier in MODEL_IDS:
            scores = np.array([row["anomaly_score"] for row in predictions[identifier]])
            expected[identifier] = {"frame_roc_auc": roc_auc_score(labels, scores),
                                    "frame_average_precision": average_precision_score(labels, scores)}
            for metric, value in expected[identifier].items():
                self.assertAlmostEqual(result["per_model"][identifier][metric], value, places=14)
        for metric in ("frame_roc_auc", "frame_average_precision"):
            effects = [expected[f"s{seed}-D"][metric] - expected[f"s{seed}-B"][metric]
                       for seed in SEEDS]
            actual = result["matched_contrasts"][metric]
            self.assertAlmostEqual(actual["equal_weight_mean"], np.mean(effects), places=14)
            self.assertAlmostEqual(actual["sample_SD_across_source_seeds"], np.std(effects, ddof=1), places=14)
            for seed, value in zip(SEEDS, effects):
                self.assertAlmostEqual(actual["per_seed_D_minus_B"][str(seed)], value, places=14)
        ensemble_d = np.mean([[row["anomaly_score"] for row in predictions[f"s{seed}-D"]]
                              for seed in SEEDS], axis=0)
        ensemble_b = np.mean([[row["anomaly_score"] for row in predictions[f"s{seed}-B"]]
                              for seed in SEEDS], axis=0)
        ensemble_effect = roc_auc_score(labels, ensemble_d) - roc_auc_score(labels, ensemble_b)
        self.assertNotAlmostEqual(result["matched_contrasts"]["frame_roc_auc"]["equal_weight_mean"], ensemble_effect)
        self.assertEqual(result["original_frames"], 7)
        self.assertEqual(result["distinct_parent_clips"], 2)
        self.assertEqual(result["normal_frames"], 3)
        self.assertEqual(result["anomalous_frames"], 4)
        self.assertFalse(result["score_normalization_performed"])
        self.assertFalse(result["score_ensemble_performed"])
        self.assertFalse(result["threshold_fitting_performed"])
        self.assertFalse(result["pixel_localization_metric"])

    def test_cluster_intervals_match_independent_shared_draw_weighted_sklearn(self):
        records, predictions, labels_by_clip = self.fixture()
        replicates, seed = 64, 191
        weights, rejected = draw_clip_multiplicities(records, labels_by_clip, replicates, seed)
        result = evaluate_paired_models(records, predictions, labels_by_clip,
                                        bootstrap_replicates=replicates, bootstrap_seed=seed)
        labels, _, parents = align_frame_predictions(records, predictions[MODEL_IDS[0]], labels_by_clip)
        distributions = {"frame_roc_auc": [], "frame_average_precision": []}
        for clip_weights in weights:
            frame_weights = clip_weights[parents]
            roc_effects, ap_effects = [], []
            for source_seed in SEEDS:
                b = [row["anomaly_score"] for row in predictions[f"s{source_seed}-B"]]
                d = [row["anomaly_score"] for row in predictions[f"s{source_seed}-D"]]
                roc_effects.append(roc_auc_score(labels, d, sample_weight=frame_weights)
                                   - roc_auc_score(labels, b, sample_weight=frame_weights))
                ap_effects.append(average_precision_score(labels, d, sample_weight=frame_weights)
                                  - average_precision_score(labels, b, sample_weight=frame_weights))
            distributions["frame_roc_auc"].append(np.mean(roc_effects))
            distributions["frame_average_precision"].append(np.mean(ap_effects))
        for metric, values in distributions.items():
            expected = np.quantile(values, [.025, .975], method="linear")
            np.testing.assert_allclose(result["matched_contrasts"][metric]["conditional_parent_clip_95_percentile_interval"],
                                       expected, rtol=0, atol=1e-14)
        self.assertEqual(result["bootstrap"]["rejected_single_class_draws"], rejected)
        self.assertEqual(result["bootstrap"]["unit"], "whole_parent_clip")
        self.assertTrue(result["bootstrap"]["same_clip_draws_for_all_six_models"])
        self.assertFalse(result["bootstrap"]["seeds_resampled"])
        self.assertEqual(result["bootstrap"]["independent_sklearn_crosschecks"], 24)

    def test_pure_single_class_clips_are_kept_but_degenerate_draws_are_redrawn(self):
        records = [{"sample_id": "Test001", "frame_count": 3},
                   {"sample_id": "Test002", "frame_count": 2}]
        labels = {"Test001": np.ones(3, dtype=np.bool_), "Test002": np.zeros(2, dtype=np.bool_)}
        weights, rejected = draw_clip_multiplicities(records, labels, 64, 191)
        self.assertEqual(weights.shape, (64, 2))
        np.testing.assert_array_equal(weights, np.ones((64, 2), dtype=np.int64))
        self.assertGreater(rejected, 0)
        again, rejected_again = draw_clip_multiplicities(records, labels, 64, 191)
        np.testing.assert_array_equal(again, weights)
        self.assertEqual(rejected_again, rejected)

    def test_exact_model_matrix_and_two_class_pool_are_required(self):
        records, predictions, labels = self.fixture()
        for changed in ({key: value for key, value in predictions.items() if key != "s43-D"},
                        {**predictions, "s42-V": predictions["s42-B"]}):
            with self.assertRaises(ValueError):
                evaluate_paired_models(records, changed, labels, bootstrap_replicates=2)
        for constant in (0, 1):
            invalid = {record["sample_id"]: np.full(record["frame_count"], constant, dtype=np.int64)
                       for record in records}
            with self.assertRaises(ValueError):
                evaluate_paired_models(records, predictions, invalid, bootstrap_replicates=2)
        with self.assertRaises(ValueError):
            draw_clip_multiplicities(records, labels, replicates=1)

    def test_identical_paired_predictions_have_exactly_zero_effect_and_interval(self):
        records, rows, labels = alignment_fixture()
        predictions = {identifier: copy.deepcopy(rows) for identifier in MODEL_IDS}
        result = evaluate_paired_models(records, predictions, labels,
                                        bootstrap_replicates=32, bootstrap_seed=91)
        for metric in ("frame_roc_auc", "frame_average_precision"):
            contrast = result["matched_contrasts"][metric]
            self.assertEqual(contrast["equal_weight_mean"], 0.0)
            self.assertEqual(contrast["sample_SD_across_source_seeds"], 0.0)
            self.assertEqual(contrast["conditional_parent_clip_95_percentile_interval"], [0.0, 0.0])

    def test_embedded_model_identity_cannot_contradict_score_file_identity(self):
        records, predictions, labels = self.fixture()
        predictions["s42-B"][0]["model_id"] = "s42-D"
        with self.assertRaises(ValueError):
            evaluate_paired_models(records, predictions, labels, bootstrap_replicates=2)


if __name__ == "__main__":
    unittest.main()
