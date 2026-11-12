"""Native-frame I3D coverage for the declared regenerated-feature pilot.

Unlike the linked author extractor, preserve the final incomplete native span.
Padding repeats the last input frame; it never creates new target frame ordinals.
"""
from numbers import Integral
import numpy as np

POLICY = 'native_stride16_repeat_last_tail_v1'


def native_support(frame_count):
    if isinstance(frame_count, (bool, np.bool_)) or not isinstance(frame_count, Integral) or frame_count <= 0:
        raise ValueError('Native frame count must be a positive integer')
    n = int(frame_count)
    start = np.arange(0, n, 16, dtype=np.int64)
    raw = start[:, None] + np.arange(16, dtype=np.int64)[None]
    return {'native_support_start0': start, 'native_support_stop0': np.minimum(start + 16, n),
            'input_ordinals0': np.minimum(raw, n - 1), 'padding_mask': raw >= n}


def pad_tail(frames):
    if not 1 <= len(frames) <= 16:
        raise ValueError('A native input block must contain1to16frames')
    return list(frames) + [frames[-1]] * (16 - len(frames))
