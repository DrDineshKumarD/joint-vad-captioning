import unittest
import torch
from vad.frame_scoring import overlap_mean_scores


class FrameScoringTests(unittest.TestCase):
    def test_overlapping_windows_keep_original_positions(self):
        scores,count=overlap_mean_scores(4,[[1,2,3],[2,3,4]],[[True]*3]*2,[.2,.8])
        torch.testing.assert_close(scores,torch.tensor([.2,.5,.5,.8],dtype=torch.float64))
        self.assertEqual(count.tolist(),[1,2,2,1])

    def test_padded_last_frame_has_one_vote(self):
        scores,count=overlap_mean_scores(2,[[1,2,2,2]],[[True,True,False,False]],[.7])
        self.assertEqual(count.tolist(),[1,1])
        self.assertEqual(scores.tolist(),[.7,.7])

    def test_missing_coverage_and_invalid_indices_fail(self):
        for args in [(3,[[1,2]],[[True,True]],[.5]),(2,[[0,1]],[[True,True]],[.5]),
                     (2,[[1,1,2]],[[True,True,True]],[.5]),(2,[[1,2]],[[True,True]],[float('nan')])]:
            with self.assertRaises(ValueError):overlap_mean_scores(*args)

    def test_fractional_indices_or_nonboolean_masks_are_rejected(self):
        with self.assertRaises(ValueError):overlap_mean_scores(2,[[1.5,2]],[[True,True]],[.5])
        with self.assertRaises(ValueError):overlap_mean_scores(2,[[1,2]],[[1,1]],[.5])


if __name__=='__main__':unittest.main()
