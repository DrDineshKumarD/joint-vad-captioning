"""Synthetic-only exact XD metrics; no dataset/reference files are opened."""
from __future__ import annotations

import copy
import unittest

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from vad.xd_metrics import (ENDPOINTS, MODEL_IDS, build_ranked_cluster_counts,
                            draw_cluster_multiplicities, evaluate_paired_models,
                            weighted_rank_metrics)


def expected_metrics(labels, scores, weights=None):
    precision, recall, _ = precision_recall_curve(labels, scores, sample_weight=weights)
    return {"roc_auc": roc_auc_score(labels, scores, sample_weight=weights),
            "average_precision": average_precision_score(labels, scores, sample_weight=weights),
            "trapezoidal_pr_auc": auc(recall, precision)}


def fixture():
    records = [{"sample_id": f"p{i}", "frame_count": count} for i, count in enumerate((17, 32, 33, 34))]
    rng = np.random.default_rng(73)
    labels = {row["sample_id"]: rng.integers(0, 2, row["frame_count"], dtype=np.uint8) for row in records}
    # Three parents in one source component, so this also checks parent joining.
    clusters = {"p0": "scene-a", "p1": "scene-a", "p2": "scene-a", "p3": "scene-b"}
    predictions = {model: {row["sample_id"]: rng.integers(0, 6, row["frame_count"]) / 5
                           for row in records} for model in MODEL_IDS}
    return records, predictions, labels, clusters


class ExactRankMetricsTests(unittest.TestCase):
    def test_random_ties_and_integer_component_weights_match_sklearn(self):
        rng = np.random.default_rng(916)
        for count, components, score_levels in ((1001, 7, 11), (37, 3, 1), (205, 9, 200)):
            labels = rng.integers(0, 2, count, dtype=np.uint8)
            scores = rng.integers(0, score_levels, count) / max(score_levels, 1)
            groups = rng.integers(0, components, count)
            prepared = build_ranked_cluster_counts(labels, scores, groups, components)
            weights = rng.integers(0, 7, (19, components))
            weights[:, 0] += 1
            result = weighted_rank_metrics(prepared, weights, chunk_size=3)
            for draw in range(len(weights)):
                expected = expected_metrics(labels, scores, weights[draw, groups])
                for metric, value in expected.items():
                    self.assertAlmostEqual(result[metric][draw], value, places=12)

    def test_zero_mass_leading_and_middle_ties(self):
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8)
        scores = np.array([1., .9, .8, .7, .6, .5, .4, .3])
        groups = np.array([0, 0, 1, 2, 2, 1, 2, 1])
        prepared = build_ranked_cluster_counts(labels, scores, groups, 3)
        weights = np.array([[0, 1, 2], [1, 0, 1], [3, 2, 0]])
        result = weighted_rank_metrics(prepared, weights)
        for draw in range(len(weights)):
            for metric, value in expected_metrics(labels, scores, weights[draw, groups]).items():
                self.assertAlmostEqual(result[metric][draw], value, places=12)

    def test_ap_and_trapezoidal_pr_are_explicitly_different(self):
        labels, scores, groups = np.array([0, 1, 0, 1]), np.array([.9, .8, .7, .6]), np.array([0, 0, 1, 1])
        values = weighted_rank_metrics(build_ranked_cluster_counts(labels, scores, groups, 2), np.ones((1, 2), dtype=int))
        self.assertAlmostEqual(values["average_precision"][0], .5)
        self.assertAlmostEqual(values["trapezoidal_pr_auc"][0], 1 / 3)
        self.assertNotEqual(values["average_precision"][0], values["trapezoidal_pr_auc"][0])

    def test_exact_nearby_scores_are_not_binned(self):
        labels, groups = np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])
        scores = np.array([.5, np.nextafter(.5, 1), np.nextafter(.5, 0), .8])
        prepared = build_ranked_cluster_counts(labels, scores, groups, 2)
        self.assertEqual(prepared.distinct_score_count, 4)
        result = weighted_rank_metrics(prepared, np.ones((1, 2), dtype=int))
        self.assertEqual(result["roc_auc"][0], 1.)

    def test_chunk_size_does_not_change_results(self):
        rng = np.random.default_rng(4)
        labels, scores, groups = rng.integers(0, 2, 101), rng.random(101), np.arange(101) % 4
        prepared = build_ranked_cluster_counts(labels, scores, groups, 4)
        weights = rng.integers(1, 5, (15, 4))
        left, right = weighted_rank_metrics(prepared, weights, 1), weighted_rank_metrics(prepared, weights, 11)
        for metric in left:
            np.testing.assert_array_equal(left[metric], right[metric])

    def test_invalid_rank_inputs_fail(self):
        valid = (np.array([0, 1]), np.array([.2, .8]), np.array([0, 1]), 2)
        for position, bad in ((0, [0., 1.]), (0, [0, 2]), (1, [False, True]),
                              (1, [.2, np.nan]), (1, [-.1, .8]), (1, [.2]),
                              (2, [0., 1.]), (2, [-1, 1]), (2, [0, 2]), (3, True)):
            args = list(valid)
            args[position] = bad
            with self.subTest(position=position, bad=bad), self.assertRaises(ValueError):
                build_ranked_cluster_counts(*args)

    def test_invalid_weights_and_single_class_draw_fail(self):
        prepared = build_ranked_cluster_counts([0, 1], [.2, .8], [0, 1], 2)
        for weights in ([[0, 0]], [[0, 1]], [[1, 0]], [[-.1, 1]], [[1., 1.]], [[True, True]], [[1, 1, 1]]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                weighted_rank_metrics(prepared, weights)
        with self.assertRaises(ValueError):
            weighted_rank_metrics(prepared, [[1, 1]], chunk_size=True)
        with self.assertRaises(ValueError):
            weighted_rank_metrics(prepared, np.array([[2**63, 1]], dtype=np.uint64))


class PairedXDMetricTests(unittest.TestCase):
    def test_paired_native_legacy_support_and_crosschecks(self):
        records, predictions, labels, clusters = fixture()
        statistics, artifact = evaluate_paired_models(records, predictions, labels, clusters,
            bootstrap_replicates=23, bootstrap_chunk_size=2)
        self.assertEqual(statistics["primary_endpoint"], "legacy_trapezoidal_pr_auc")
        self.assertEqual([row["legacy_frame_count"] for row in statistics["parent_support_lengths"]], [16, 16, 32, 32])
        self.assertEqual(statistics["supports"]["native"]["frames"], 116)
        self.assertEqual(statistics["supports"]["legacy"]["frames"], 96)
        self.assertEqual(artifact["metric_draws_by_model"].shape, (6, 4, 23))
        self.assertEqual(artifact["cluster_multiplicities"].shape, (23, 2))
        np.testing.assert_array_equal(artifact["cluster_multiplicities"].sum(axis=1), np.full(23, 2))
        self.assertGreater(statistics["bootstrap"]["independent_sklearn_metric_crosschecks"], 36)
        # Reconstruct a complete draw by repeating whole components and compare.
        parent_groups = [0, 0, 0, 1]
        for model_index, model in enumerate(MODEL_IDS):
            for draw_index in (0, 7, 22):
                component_weights = artifact["cluster_multiplicities"][draw_index]
                for view in ("legacy", "native"):
                    ll, ss, ww = [], [], []
                    for row, group, lengths in zip(records, parent_groups, statistics["parent_support_lengths"], strict=True):
                        sample = row["sample_id"]
                        count = lengths[f"{view}_frame_count"]
                        ll.extend(labels[sample][:count])
                        ss.extend(predictions[model][sample][:count])
                        ww.extend([component_weights[group]] * count)
                    expected = expected_metrics(np.array(ll), np.array(ss), np.array(ww))
                    for metric, value in expected.items():
                        endpoint = f"{view}_{metric}"
                        if endpoint in ENDPOINTS:
                            self.assertAlmostEqual(artifact["metric_draws_by_model"][model_index, ENDPOINTS.index(endpoint), draw_index], value, places=12)
        expected_effects = np.mean(artifact["metric_draws_by_model"][1::2] - artifact["metric_draws_by_model"][::2], axis=0)
        np.testing.assert_array_equal(artifact["equal_weight_seed_mean_D_minus_B_draws"], expected_effects)
        for index, endpoint in enumerate(ENDPOINTS):
            expected_interval = np.quantile(expected_effects[index], [.025, .975], method="linear")
            np.testing.assert_array_equal(statistics["matched_contrasts"][endpoint]["conditional_cluster_95_percentile_interval"], expected_interval)
            values = [statistics["per_model"][f"s{seed}-D"][endpoint] - statistics["per_model"][f"s{seed}-B"][endpoint] for seed in (42, 43, 44)]
            self.assertEqual(statistics["matched_contrasts"][endpoint]["sample_SD_across_source_seeds"], float(np.std(values, ddof=1)))

    def test_identical_arms_have_exact_zero_effect_and_interval(self):
        records, predictions, labels, clusters = fixture()
        for seed in (42, 43, 44):
            predictions[f"s{seed}-D"] = predictions[f"s{seed}-B"]
        statistics, artifact = evaluate_paired_models(records, predictions, labels, clusters, bootstrap_replicates=7)
        np.testing.assert_array_equal(artifact["equal_weight_seed_mean_D_minus_B_draws"], np.zeros((4, 7)))
        for contrast in statistics["matched_contrasts"].values():
            self.assertEqual(contrast["conditional_cluster_95_percentile_interval"], [0., 0.])

    def test_tail_changes_cannot_affect_legacy_primary(self):
        records, predictions, labels, clusters = fixture()
        changed = copy.deepcopy(predictions)
        for model in MODEL_IDS:
            for row in records:
                count = 16 * ((row["frame_count"] - 1) // 16)
                changed[model][row["sample_id"]][count:] = 1 - changed[model][row["sample_id"]][count:]
        left, la = evaluate_paired_models(records, predictions, labels, clusters, bootstrap_replicates=9)
        right, ra = evaluate_paired_models(records, changed, labels, clusters, bootstrap_replicates=9)
        np.testing.assert_array_equal(la["metric_draws_by_model"][:, 0], ra["metric_draws_by_model"][:, 0])
        for model in MODEL_IDS:
            self.assertEqual(left["per_model"][model][ENDPOINTS[0]], right["per_model"][model][ENDPOINTS[0]])
        self.assertTrue(np.any(la["metric_draws_by_model"][:, 1:] != ra["metric_draws_by_model"][:, 1:]))

    def test_single_class_draws_rejected_and_deterministic(self):
        records = [{"sample_id": "normal", "frame_count": 17}, {"sample_id": "positive", "frame_count": 17}]
        labels, clusters = {"normal": np.zeros(17, dtype=int), "positive": np.ones(17, dtype=int)}, {"normal": "a", "positive": "b"}
        left, lm = draw_cluster_multiplicities(records, labels, clusters, replicates=29, seed=7)
        right, rm = draw_cluster_multiplicities(records, labels, clusters, replicates=29, seed=7)
        np.testing.assert_array_equal(left, np.ones((29, 2), dtype=int))
        np.testing.assert_array_equal(left, right)
        self.assertEqual(lm, rm)
        self.assertGreater(lm["rejected_single_class_draws"], 0)
        self.assertEqual(lm["attempts"], 29 + lm["rejected_single_class_draws"])
        with self.assertRaisesRegex(ValueError, "Unable to draw"):
            draw_cluster_multiplicities(records, labels, clusters, replicates=29, seed=7, max_attempts=29)

    def test_legacy_single_class_is_rejected_before_any_metric(self):
        records, predictions, labels, clusters = fixture()
        labels = {row["sample_id"]: np.zeros(row["frame_count"], dtype=int) for row in records}
        labels["p0"][-1] = 1
        with self.assertRaisesRegex(ValueError, "Native and legacy"):
            evaluate_paired_models(records, predictions, labels, clusters, bootstrap_replicates=2)

    def test_rejection_requires_two_classes_in_both_views_on_same_draws(self):
        # Scene a is two-class natively but has only normal legacy frames;
        # scene b is positive in both. Thus every accepted draw needs both.
        records = [{"sample_id": "a", "frame_count": 17}, {"sample_id": "b", "frame_count": 17}]
        normal_with_positive_tail = np.zeros(17, dtype=int)
        normal_with_positive_tail[-1] = 1
        labels = {"a": normal_with_positive_tail, "b": np.ones(17, dtype=int)}
        draws, metadata = draw_cluster_multiplicities(records, labels, {"a": "a", "b": "b"}, replicates=31, seed=8)
        np.testing.assert_array_equal(draws, np.ones((31, 2), dtype=int))
        self.assertEqual(metadata["two_class_requirement"], "both_native_and_legacy_supports")
        self.assertGreater(metadata["rejected_single_class_draws"], 0)

    def test_bad_full_coverage_and_model_membership_fail(self):
        records, predictions, labels, clusters = fixture()
        bad = copy.deepcopy(predictions)
        bad[MODEL_IDS[-1]]["p0"] = bad[MODEL_IDS[-1]]["p0"][:-1]
        with self.assertRaises(ValueError):
            evaluate_paired_models(records, bad, labels, clusters, bootstrap_replicates=2)
        for mutated in ({key: value for key, value in predictions.items() if key != MODEL_IDS[0]},
                        {**predictions, "alternative": predictions[MODEL_IDS[0]]}):
            with self.assertRaises(ValueError):
                evaluate_paired_models(records, mutated, labels, clusters, bootstrap_replicates=2)
        for bad_labels, bad_clusters, bad_records in (({**labels, "extra": [0]}, clusters, records),
                (labels, {sample: "same" for sample in clusters}, records),
                (labels, clusters, records + [records[0]])):
            with self.assertRaises(ValueError):
                evaluate_paired_models(bad_records, predictions, bad_labels, bad_clusters, bootstrap_replicates=2)

    def test_short_legacy_support_and_invalid_controls_fail(self):
        records, predictions, labels, clusters = fixture()
        records[0]["frame_count"] = 16
        labels["p0"] = labels["p0"][:16]
        for model in MODEL_IDS:
            predictions[model]["p0"] = predictions[model]["p0"][:16]
        with self.assertRaisesRegex(ValueError, "no frames"):
            evaluate_paired_models(records, predictions, labels, clusters, bootstrap_replicates=2)
        records, predictions, labels, clusters = fixture()
        for kwargs in ({"bootstrap_replicates": True}, {"bootstrap_replicates": 1},
                       {"bootstrap_seed": -1}, {"bootstrap_seed": True},
                       {"max_attempts": 1_000_001}, {"max_attempts": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                evaluate_paired_models(records, predictions, labels, clusters, **kwargs)


if __name__ == "__main__":
    unittest.main()
