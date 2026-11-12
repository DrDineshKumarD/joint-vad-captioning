"""Source-compatible dense timing, pixel replay and complete support tests."""
from fractions import Fraction
import hashlib
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np
import torch

from vad.data import decode_segment
from vad.ucf_dense_data_20261023 import (
    build_timeline, dense_windows, iter_verified_clips, overlap_mean_probabilities,
)


def timeline(n=90, rate=30, final_duration=1):
    return build_timeline(
        list(range(n)), [1] * n, [rate] * n, pts_present=[True] * n,
        durations=[1] * (n - 1) + [final_duration], duration_present=[True] * n,
        stream_start_time=0, stream_time_base=Fraction(1, rate),
    )


class DenseTimingTests(unittest.TestCase):
    def test_regular_overlap_votes_all_native_positions(self):
        native = timeline()
        windows = dense_windows(native)
        self.assertEqual([(w.start, w.end) for w in windows], [(0, 2), (1, 3)])
        self.assertEqual([(w.support_start0, w.support_stop0) for w in windows], [(0, 60), (30, 90)])
        scores, votes = overlap_mean_probabilities(90, windows, np.array([.25, .75], np.float32))
        np.testing.assert_array_equal(scores, [.25] * 30 + [.5] * 30 + [.75] * 30)
        np.testing.assert_array_equal(votes, [1] * 30 + [2] * 30 + [1] * 30)
        self.assertEqual(scores.dtype, np.float64)

    def test_fractional_tail_covers_last_frame(self):
        native = timeline(91)
        windows = dense_windows(native)
        self.assertEqual(windows[-1].start, Fraction(31, 30))
        self.assertEqual(windows[-1].end, Fraction(91, 30))
        self.assertEqual(windows[-1].support_stop0, 91)
        scores, votes = overlap_mean_probabilities(91, windows, np.ones(len(windows), np.float32))
        self.assertTrue(np.all(votes > 0))
        np.testing.assert_array_equal(scores, np.ones(91))

    def test_short_low_rate_repetitions_are_not_extra_votes(self):
        native = timeline(2, rate=2)
        window, = dense_windows(native)
        self.assertEqual(sum(window.repeated), 14)
        self.assertEqual(window.support_stop0, 2)
        scores, votes = overlap_mean_probabilities(2, [window], np.array([.125], np.float32))
        np.testing.assert_array_equal(votes, [1, 1])
        np.testing.assert_array_equal(scores, [.125, .125])

    def test_explicit_last_step_fallback_and_bad_final_duration(self):
        native = timeline(3, final_duration=0)
        self.assertEqual(native.end_rule, "fallback_last_positive_adjacent_pts_step")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            timeline(3, final_duration=2)
        with self.assertRaisesRegex(ValueError, "single frame"):
            timeline(1, final_duration=0)

    def test_source_float_nearest_counterexample(self):
        last = dense_windows(timeline(63))[-1]
        self.assertEqual(last.start, Fraction(1, 10))
        self.assertEqual(last.requested_times[10], 1.35)
        self.assertEqual(last.selected_ordinals0[10], 41)

    def test_no_implicit_logit_or_float64_input(self):
        windows = dense_windows(timeline())
        for values in (np.array([.25, .75], np.float64), np.array([-1., 1.], np.float32),
                       np.array([np.nan, .5], np.float32)):
            with self.assertRaises(ValueError):
                overlap_mean_probabilities(90, windows, values)


class DensePixelReplayTests(unittest.TestCase):
    def test_streamed_pixels_match_unchanged_source_loader(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "source.mp4"
                with av.open(str(path), "w") as out:
                    stream = out.add_stream("mpeg4", rate=30)
                    stream.width, stream.height, stream.pix_fmt = 48, 32, "yuv420p"
                    for i in range(91):
                        rgb = np.zeros((32, 48, 3), np.uint8)
                        rgb[:, :, 0] = (i * 3) % 256
                        rgb[:, :, 1] = np.arange(48)[None, :] * 5
                        rgb[:, :, 2] = np.arange(32)[:, None] * 7
                        for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                            out.mux(packet)
                    for packet in stream.encode():
                        out.mux(packet)
                with av.open(str(path)) as source:
                    stream = source.streams.video[0]
                    stream.codec_context.thread_count = 1
                    frames = list(source.decode(stream))
                    native = build_timeline(
                        [f.pts for f in frames], [f.time_base.numerator for f in frames],
                        [f.time_base.denominator for f in frames], pts_present=[True] * len(frames),
                        durations=[f.duration or 0 for f in frames],
                        duration_present=[f.duration is not None for f in frames],
                        stream_start_time=stream.start_time, stream_time_base=stream.time_base,
                    )
                    hashes = np.array([
                        list(hashlib.sha256(f.to_ndarray(format="rgb24").tobytes()).digest()) for f in frames
                    ], np.uint8)
                    widths, heights = [f.width for f in frames], [f.height for f in frames]
                windows = dense_windows(native)
                clips = list(iter_verified_clips(path, native, windows, rgb_sha256=hashes,
                                                  widths=widths, heights=heights))
                self.assertEqual(len(clips), len(windows))
                for window, clip in zip(windows, clips):
                    expected = decode_segment(path, float(window.start), float(window.end), 16, 224)
                    for key in ("video", "requested_frame_times", "sampled_frame_times",
                                "repeated_frame_mask", "outside_interval_mask"):
                        self.assertTrue(torch.equal(clip[key], expected[key]), key)
                wrong = hashes.copy()
                wrong[0, 0] ^= np.uint8(1)
                with self.assertRaisesRegex(ValueError, "RGB identity"):
                    list(iter_verified_clips(path, native, windows, rgb_sha256=wrong,
                                             widths=widths, heights=heights))
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
