"""Regression checks for rank metrics and validation-only threshold selection."""
from __future__ import annotations

import copy
import math
import random
import unittest

from vad.metrics import detection_metrics, select_validation_threshold


def records(labels, scores, *, split='val'):
    return [{'sample_id': f'sample_{index}', 'binary_label': label,
             'anomaly_score': score, 'split': split}
            for index, (label, score) in enumerate(zip(labels, scores))]


class DetectionMetricTests(unittest.TestCase):
    def test_perfect_and_reversed_order(self):
        perfect = detection_metrics(records([0, 0, 1, 1], [.1, .2, .8, .9]), .5)
        self.assertEqual((perfect['video_roc_auc'], perfect['average_precision']), (1., 1.))
        self.assertEqual((perfect['tp'], perfect['fp'], perfect['tn'], perfect['fn']), (2, 0, 2, 0))
        for field in ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f1'):
            self.assertEqual(perfect[field], 1.)
        self.assertEqual(perfect['false_positive_rate'], 0.)
        reversed_result = detection_metrics(records([1, 1, 0, 0], [.1, .2, .8, .9]))
        self.assertEqual(reversed_result['video_roc_auc'], 0.)
        self.assertAlmostEqual(reversed_result['average_precision'], (1 / 3 + 2 / 4) / 2)

    def test_average_precision_is_stepwise_and_ties_are_grouped(self):
        # Retrieval order P,N,P gives AP=(1 + 2/3)/2, not trapezoidal PR area.
        result = detection_metrics(records([1, 0, 1], [.9, .8, .7]))
        self.assertAlmostEqual(result['average_precision'], 5 / 6)
        tied = detection_metrics(records([1, 0, 1, 0], [.4] * 4))
        self.assertEqual((tied['video_roc_auc'], tied['average_precision']), (.5, .5))

    def test_results_are_invariant_to_record_order_and_leave_inputs_untouched(self):
        rows = records([1, 0, 1, 0, 1, 0], [.8, .2, .8, .8, .1, .3])
        original = copy.deepcopy(rows)
        expected = detection_metrics(rows, .8)
        expected_threshold = select_validation_threshold(rows)
        random.Random(41).shuffle(rows)
        self.assertEqual(detection_metrics(rows, .8), expected)
        self.assertEqual(select_validation_threshold(rows), expected_threshold)
        self.assertEqual(sorted(rows, key=lambda row: row['sample_id']), original)

    def test_optional_scores_are_evaluated_separately(self):
        rows = records([0, 1], [.2, .8])
        for row, visual, reconstruction in zip(rows, [.9, .1], [.5, .5]):
            row['visual_only_score'] = visual
            row['reconstruction_score'] = reconstruction
        result = detection_metrics(rows)
        self.assertEqual(result['visual_only_roc_auc'], 0.)
        self.assertEqual(result['visual_only_average_precision'], .5)
        self.assertEqual(result['reconstruction_roc_auc'], .5)
        self.assertEqual(result['reconstruction_average_precision'], .5)
        del rows[1]['visual_only_score']
        with self.assertRaisesRegex(ValueError, 'every row'):
            detection_metrics(rows)

    def test_threshold_includes_equal_scores_and_zero_denominators(self):
        result = detection_metrics(records([0, 1, 1], [.5, .5, .4]), .5)
        self.assertEqual(result['threshold_comparator'], '>=')
        self.assertEqual((result['tp'], result['fp'], result['tn'], result['fn']), (1, 1, 0, 1))
        self.assertEqual(result['precision'], .5)
        self.assertEqual(result['recall'], .5)
        self.assertEqual(result['f1'], .5)
        none_positive = detection_metrics(records([0, 1], [.1, .2]), 1.)
        self.assertEqual(none_positive['precision'], 0.)
        self.assertEqual(none_positive['f1'], 0.)

    def test_strict_comparator_excludes_ties_without_changing_rank_metrics(self):
        rows = records([0, 0, 1, 1, 1], [.5, .7, .5, .6, .4])
        legacy = detection_metrics(rows, .5)
        explicit_inclusive = detection_metrics(rows, .5, comparator='>=')
        self.assertEqual(legacy, explicit_inclusive)
        self.assertEqual((legacy['tp'], legacy['fp'], legacy['tn'], legacy['fn']), (2, 2, 0, 1))
        strict = detection_metrics(rows, .5, comparator='>')
        self.assertEqual(strict['threshold_comparator'], '>')
        self.assertEqual((strict['tp'], strict['fp'], strict['tn'], strict['fn']), (1, 1, 1, 2))
        self.assertEqual(strict['video_roc_auc'], legacy['video_roc_auc'])
        self.assertEqual(strict['average_precision'], legacy['average_precision'])
        self.assertEqual(strict['recall'], 1 / 3)
        self.assertEqual(strict['false_positive_rate'], .5)
        # With no threshold, valid comparator choices leave rank-only results intact.
        rank_only = detection_metrics(rows)
        self.assertNotIn('threshold_comparator', rank_only)
        self.assertEqual(detection_metrics(rows, comparator='>'), rank_only)

    def test_strict_normal_boundary_preserves_156_normal_false_alarm_budget(self):
        rows = records([0] * 156 + [1] * 3, list(range(156)) + [140, 141, 160])
        strict = detection_metrics(rows, 140, comparator='>')
        inclusive = detection_metrics(rows, 140)
        self.assertEqual((strict['fp'], strict['tn'], strict['tp'], strict['fn']), (15, 141, 2, 1))
        self.assertEqual(strict['false_positive_rate'], 15 / 156)
        self.assertLessEqual(strict['false_positive_rate'], .1)
        self.assertEqual(inclusive['fp'], 16)
        self.assertGreater(inclusive['false_positive_rate'], .1)

    def test_invalid_comparator_is_rejected_even_without_a_threshold(self):
        rows = records([0, 1], [.2, .8])
        for comparator in ('<', '<=', '==', 'gt', ' >=', '', None, True, 1, ['>']):
            for threshold in (None, .5):
                with self.subTest(comparator=comparator, threshold=threshold):
                    with self.assertRaisesRegex(ValueError, 'comparator'):
                        detection_metrics(rows, threshold, comparator=comparator)

    def test_missing_class_has_explicit_limitations_and_json_safe_metrics(self):
        all_normal = detection_metrics(records([0, 0], [.1, .9]), .5)
        self.assertIsNone(all_normal['video_roc_auc'])
        self.assertEqual(all_normal['average_precision'], 0.)
        self.assertEqual(all_normal['recall'], 0.)
        self.assertTrue(all_normal['limitations'])
        all_anomalous = detection_metrics(records([1, 1], [.1, .9]), .5)
        self.assertIsNone(all_anomalous['video_roc_auc'])
        self.assertEqual(all_anomalous['average_precision'], 1.)
        self.assertEqual(all_anomalous['specificity'], 0.)
        for result in (all_normal, all_anomalous):
            for value in result.values():
                if isinstance(value, float):
                    self.assertTrue(math.isfinite(value))

    def test_invalid_records_are_rejected(self):
        valid = records([0, 1], [.1, .9])
        for invalid in ([], None):
            with self.assertRaises(ValueError):
                detection_metrics(invalid)
        duplicate = copy.deepcopy(valid)
        duplicate[1]['sample_id'] = duplicate[0]['sample_id']
        with self.assertRaisesRegex(ValueError, 'duplicate sample_id'):
            detection_metrics(duplicate)
        for score in (float('nan'), float('inf'), -float('inf'), '0.2', True, None):
            rows = copy.deepcopy(valid)
            rows[0]['anomaly_score'] = score
            with self.subTest(score=score), self.assertRaises(ValueError):
                detection_metrics(rows)
        for label in (-1, 2, '1', True, None):
            rows = copy.deepcopy(valid)
            rows[0]['binary_label'] = label
            with self.subTest(label=label), self.assertRaises(ValueError):
                detection_metrics(rows)
        with self.assertRaises(ValueError):
            detection_metrics(valid, float('inf'))


class ValidationThresholdTests(unittest.TestCase):
    def test_perfect_threshold_and_exact_operating_point(self):
        rows = records([0, 0, 1, 1], [.1, .3, .7, .9])
        selection = select_validation_threshold(rows)
        self.assertEqual(selection, {'threshold': .7, 'selection_rule': 'youden_j',
                                    'validation_sample_count': 4, 'validation_metric_value': 1.})
        metrics = detection_metrics(rows, selection['threshold'])
        self.assertEqual(metrics['tp'], 2)
        self.assertEqual(metrics['fp'], 0)
        self.assertEqual(metrics['recall'] - metrics['false_positive_rate'],
                         selection['validation_metric_value'])

    def test_constant_scores_exclude_all_negative_sentinel(self):
        rows = records([0, 1, 0, 1], [.25] * 4)
        selection = select_validation_threshold(rows)
        self.assertEqual(selection['threshold'], .25)
        self.assertEqual(selection['validation_metric_value'], 0.)
        self.assertTrue(math.isfinite(selection['threshold']))
        result = detection_metrics(rows, selection['threshold'])
        self.assertEqual((result['tp'], result['fp']), (2, 2))

    def test_ties_prefer_highest_observed_threshold(self):
        # J=.5 at threshold .9 and again at .7; retain .9.
        rows = records([1, 0, 1, 0], [.9, .8, .7, .6])
        selection = select_validation_threshold(rows)
        self.assertEqual(selection['threshold'], .9)
        self.assertEqual(selection['validation_metric_value'], .5)

    def test_selector_rejects_test_missing_provenance_and_single_class(self):
        for split in ('test', 'train', None):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "split='val'"):
                select_validation_threshold(records([0, 1], [.1, .9], split=split))
        missing_split = records([0, 1], [.1, .9])
        del missing_split[0]['split']
        with self.assertRaisesRegex(ValueError, "split='val'"):
            select_validation_threshold(missing_split)
        with self.assertRaisesRegex(ValueError, 'both normal and anomalous'):
            select_validation_threshold(records([0, 0], [.1, .9]))
        with self.assertRaisesRegex(ValueError, 'selection rule'):
            select_validation_threshold(records([0, 1], [.1, .9]), rule='test_best')


if __name__ == '__main__':
    unittest.main()
