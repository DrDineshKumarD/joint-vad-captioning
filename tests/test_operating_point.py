"""Low-FPR boundary tests, including tied scores and the 156-normal budget."""
from __future__ import annotations

import json
import unittest

import numpy as np

from vad.operating_point import low_fpr_metrics


class LowFalsePositiveMetricTests(unittest.TestCase):
    def test_tied_normal_boundary_is_strict_and_conservative(self):
        result = low_fpr_metrics(
            [0, 0, 0, 0, 1, 1, 1], [.9, .8, .8, .1, .95, .8, .79], .5)
        self.assertEqual(result['threshold'], .8)
        self.assertEqual(result['comparator'], '>')
        self.assertEqual(result['allowed_false_positives'], 2)
        self.assertEqual(result['false_positives'], 1)
        self.assertEqual(result['true_positives'], 1)
        self.assertEqual(result['achieved_false_positive_rate'], .25)
        self.assertEqual(result['recall'], 1 / 3)

    def test_156_normals_allow_15_and_exclude_boundary_ties(self):
        normals = np.arange(156, dtype=np.float64)
        anomalies = np.array([140., 140.5, 141., 200.])
        result = low_fpr_metrics([0] * 156 + [1] * 4, np.r_[normals, anomalies])
        self.assertEqual(result['threshold'], 140.)
        self.assertEqual(result['allowed_false_positives'], 15)
        self.assertEqual(result['false_positives'], 15)
        self.assertEqual(result['true_positives'], 3)
        self.assertEqual(result['true_negatives'], 141)
        self.assertEqual(result['false_negatives'], 1)
        self.assertEqual(result['achieved_false_positive_rate'], 15 / 156)
        self.assertEqual(result['recall'], .75)
        self.assertLessEqual(result['achieved_false_positive_rate'], .1)

    def test_zero_allowance_uses_maximum_normal_score(self):
        result = low_fpr_metrics([0, 0, 0, 1, 1], [.2, .4, .8, .8, .81])
        self.assertEqual(result['threshold'], .8)
        self.assertEqual(result['allowed_false_positives'], 0)
        self.assertEqual(result['false_positives'], 0)
        self.assertEqual(result['true_positives'], 1)

    def test_constant_scores_have_chance_auc_and_no_predicted_anomalies(self):
        result = low_fpr_metrics([0, 1, 0, 1], [.5] * 4)
        self.assertEqual(result['video_roc_auc'], .5)
        self.assertEqual(result['standardized_partial_auc'], .5)
        self.assertEqual(result['false_positives'], 0)
        self.assertEqual(result['true_positives'], 0)

    def test_perfect_ranking_and_reversed_ranking(self):
        labels = [0, 0, 1, 1]
        perfect = low_fpr_metrics(labels, [.1, .2, .8, .9])
        self.assertEqual(perfect['recall'], 1.)
        self.assertEqual(perfect['video_roc_auc'], 1.)
        self.assertEqual(perfect['standardized_partial_auc'], 1.)
        reversed_result = low_fpr_metrics(labels, [.9, .8, .2, .1])
        self.assertEqual(reversed_result['video_roc_auc'], 0.)
        self.assertLess(reversed_result['standardized_partial_auc'], .5)

    def test_anomaly_scores_do_not_influence_boundary(self):
        labels = [0] * 10 + [1] * 3
        normal_scores = list(range(10))
        first = low_fpr_metrics(labels, normal_scores + [-100, 4, 100])
        second = low_fpr_metrics(labels, normal_scores + [999, 1000, 1001])
        self.assertEqual(first['threshold'], second['threshold'])
        self.assertEqual(first['false_positives'], second['false_positives'])
        self.assertNotEqual(first['recall'], second['recall'])

    def test_float64_distinctions_are_preserved_and_inputs_are_unchanged(self):
        labels = np.array([0, 0, 1], dtype=np.int64)
        scores = np.array([.5, 1., 1. + 1e-12], dtype=np.float64)
        labels_before, scores_before = labels.copy(), scores.copy()
        result = low_fpr_metrics(labels, scores)
        self.assertEqual(result['threshold'], 1.)
        self.assertEqual(result['true_positives'], 1)
        np.testing.assert_array_equal(labels, labels_before)
        np.testing.assert_array_equal(scores, scores_before)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        reordered = low_fpr_metrics(labels[::-1], scores[::-1])
        self.assertEqual(reordered, result)

    def test_invalid_inputs_and_missing_classes_are_explicitly_rejected(self):
        for value in (0, 1, -.1, 1.1, float('nan'), float('inf'), True, '.1', None):
            with self.subTest(max_fpr=value), self.assertRaisesRegex(ValueError, 'max_fpr'):
                low_fpr_metrics([0, 1], [.2, .8], value)
        for labels in ([0, 0], [1, 1]):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, 'both normal and anomalous'):
                low_fpr_metrics(labels, [.2, .8])
        for labels, scores in (
            ([], []), ([[0, 1]], [[.2, .8]]), ([0, 1], [.2]),
            ([0, 2], [.2, .8]), (['0', '1'], [.2, .8]),
            ([False, True], [.2, .8]), ([0, float('nan')], [.2, .8]),
            ([0, 1], [float('nan'), .8]), ([0, 1], [.2, float('inf')]),
            ([0, 1], ['.2', '.8']), ([0, 1], [False, True]),
            ([0, 1], [.2, .8 + 0j]),
        ):
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                low_fpr_metrics(labels, scores)


if __name__ == '__main__':
    unittest.main()
