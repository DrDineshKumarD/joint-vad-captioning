"""Synthetic checks for analysis/. No data, weights or GPU are needed."""
import unittest

import numpy as np

from analysis import anomaly_types, score_captions, score_targets
from analysis.common import ARMS, MODELS, SEEDS
from analysis.predict_targets import expected_windows


def brute(scores, labels, positive_weight, negative_weight):
    p = np.concatenate([np.repeat(s[l == 1], int(w)) for s, l, w in zip(scores, labels, positive_weight)])
    n = np.concatenate([np.repeat(s[l == 0], int(w)) for s, l, w in zip(scores, labels, negative_weight)])
    return ((p[:, None] > n) + .5 * (p[:, None] == n)).mean()


class AdditionalAnalysisTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.types = np.array(["Normal"] * 12 + ["Fighting"] * 11 + ["Abuse"] * 2)
        self.labels = [np.zeros(40, int) if t == "Normal" else (np.arange(40) // 10 == 1).astype(int) for t in self.types]
        self.scores = {(s, a): [np.round(rng.normal(size=40) + (1.5 if a == "B" else .3) * l, 1) for l in self.labels] for s in SEEDS for a in "BD"}
        self.weights = rng.integers(0, 3, len(self.types)).astype(float)

    def test_video_pairs_equal_direct_count(self):
        s, l, w = self.scores[42, "B"], self.labels, self.weights
        pairs = anomaly_types.video_pairs(s, l)
        self.assertAlmostEqual(anomaly_types.auc(pairs, w, w), 100 * brute(s, l, w, w), places=10)

    def test_group_pairs_equal_direct_count(self):
        s, l = self.scores[42, "D"], self.labels
        group = [i // 5 for i in range(len(l))]
        weights = np.array([1., 2., 0., 1., 3.])
        pairs = score_targets.group_pairs(s, l, group, 5)
        self.assertAlmostEqual(score_targets.weighted_auc(pairs, weights), brute(s, l, weights[group], weights[group]), places=12)

    def test_type_table_direction_and_small_type_rule(self):
        table = anomaly_types.analyse(self.types, {k: anomaly_types.video_pairs(v, self.labels) for k, v in self.scores.items()}, draws=200)
        self.assertEqual(len(table), 9)
        for row in table:
            if row["type"] == "Abuse":
                self.assertIsNone(row["ci95_low"])
            else:
                self.assertLess(row["ci95_high"], 0)

    def test_contrast_summary(self):
        offset = dict(zip(ARMS, (0., 1., 3., 7.)))
        values = {m: np.arange(5.) + offset[m[-1]] for m in MODELS}
        result = score_targets.summarize(values)
        self.assertEqual({k: v["mean"] for k, v in result["contrast"].items()}, {"D-B": 6, "C-A": 3, "B-A": 1, "D-C": 4, "D-A": 7})
        self.assertEqual(result["contrast"]["D-B"]["ci95"], [6, 6])

    def test_chance_captions_come_from_other_videos(self):
        videos = [f"v{i // 4}" for i in range(80)]
        order = score_captions.other_video_order(videos)
        self.assertEqual(sorted(order), list(range(80)))
        self.assertTrue(all(videos[i] != videos[j] for i, j in enumerate(order)))

    def test_window_count(self):
        for frames in range(1, 200):
            ends = {min(s + 16, frames) for s in range(0, max(frames - 16, 0) + 1, 8)} | {frames}
            self.assertEqual(expected_windows(frames), len(ends))


if __name__ == "__main__":
    unittest.main()
