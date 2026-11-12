"""Input-only dense UCF adapter preserving the trained two-second clip input.

Native ordinals are decoder order, never inferred from a nominal frame rate.
Window support uses exact timestamp fractions. Sampling reproduces the source
loader's floating-point nearest-PTS rule; image conversion imports its unchanged
center crop. This module neither reads annotations nor evaluates a model.
"""
from __future__ import annotations

import bisect
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
from numbers import Integral
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np


@dataclass(frozen=True)
class NativeTimeline:
    pts: tuple[int, ...]
    time_bases: tuple[Fraction, ...]
    times: tuple[Fraction, ...]
    source_float_times: tuple[float, ...]
    origin: Fraction
    support_end: Fraction
    end_rule: str
    final_duration: Fraction


@dataclass(frozen=True)
class DenseWindow:
    index: int
    start: Fraction
    end: Fraction
    support_start0: int
    support_stop0: int
    selected_ordinals0: tuple[int, ...]
    requested_times: tuple[float, ...]
    sampled_times: tuple[float, ...]
    repeated: tuple[bool, ...]
    outside_interval: tuple[bool, ...]


def _integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, without coercion.")
    return int(value)


def build_timeline(
    pts: Sequence[int], time_base_num: Sequence[int], time_base_den: Sequence[int],
    *, pts_present: Sequence[bool], durations: Sequence[int],
    duration_present: Sequence[bool], stream_start_time: int | None,
    stream_time_base: Fraction | None,
) -> NativeTimeline:
    """Fail closed on clocks needing a new resampling or origin policy.

The final display cell uses the decoded frame's positive duration, otherwise
the immediately preceding positive PTS step, explicitly recorded. A one-frame
video without a positive decoded duration cannot establish its support.
"""
    n = len(pts)
    if n < 1 or any(len(a) != n for a in (
        time_base_num, time_base_den, pts_present, durations, duration_present,
    )):
        raise ValueError("Empty timeline or unequal per-frame array lengths.")
    for flags in (pts_present, duration_present):
        if any(not isinstance(value, (bool, np.bool_)) for value in flags):
            raise ValueError("Presence masks must contain typed boolean values.")
    pts = tuple(_integer(value, "PTS") for value in pts)
    time_base_num = tuple(_integer(value, "Time-base numerator") for value in time_base_num)
    time_base_den = tuple(_integer(value, "Time-base denominator") for value in time_base_den)
    durations = tuple(_integer(value, "Frame duration") for value in durations)
    if not all(pts_present):
        raise ValueError("Missing PTS; no FPS fallback is permitted.")
    if any(int(a) <= 0 or int(b) <= 0 for a, b in zip(time_base_num, time_base_den)):
        raise ValueError("Missing or nonpositive frame time base.")
    bases = tuple(Fraction(int(a), int(b)) for a, b in zip(time_base_num, time_base_den))
    raw_pts = tuple(int(p) for p in pts)
    absolute = tuple(p * tb for p, tb in zip(raw_pts, bases))
    if any(b <= a for a, b in zip(absolute, absolute[1:])):
        raise ValueError("Repeated or backwards PTS requires an explicit separate policy.")
    if stream_start_time is not None:
        stream_start_time = _integer(stream_start_time, "Stream start")
        if not isinstance(stream_time_base, Fraction):
            raise ValueError("Stream time base must be an exact Fraction.")
        if stream_time_base is None or stream_time_base <= 0:
            raise ValueError("Declared stream start has no positive time base.")
        origin = int(stream_start_time) * stream_time_base
    else:
        origin = absolute[0]
    if absolute[0] != origin:
        raise ValueError("Stream origin and first decoded PTS differ; explicit review required.")
    times = tuple(t - origin for t in absolute)
    # Match _frame_time in vad.data: float(absolute) - float(origin).
    float_times = tuple(float(t) - float(origin) for t in absolute)
    if not all(math.isfinite(t) for t in float_times):
        raise ValueError("Nonfinite floating timestamp.")
    if any(b <= a for a, b in zip(float_times, float_times[1:])):
        raise ValueError("Distinct PTS collapse in source floating-point sampling.")
    final = int(durations[-1]) * bases[-1] if duration_present[-1] else Fraction(0)
    if final > 0:
        rule = "positive_decoded_final_frame_duration"
    elif n >= 2:
        final = times[-1] - times[-2]
        rule = "fallback_last_positive_adjacent_pts_step"
    else:
        raise ValueError("A single frame without positive duration has no auditable support end.")
    if n > 1 and len(set(b - a for a, b in zip(times, times[1:]))) == 1:
        if final != times[-1] - times[-2]:
            raise ValueError("Constant PTS step disagrees with final decoded duration; review required.")
    return NativeTimeline(raw_pts, bases, times, float_times, origin, times[-1] + final, rule, final)


def dense_windows(timeline: NativeTimeline) -> tuple[DenseWindow, ...]:
    """Two-second windows at one-second stride and a right-anchored final window.

    Short videos have one shorter window. Each window votes once for every
    native PTS in its half-open interval, regardless of sample repetition.
    """
    duration = timeline.support_end
    if duration <= 0:
        raise ValueError("Nonpositive timeline support.")
    width = min(Fraction(2), duration)
    tail = duration - width
    starts = [Fraction(i) for i in range(int(tail) + 1)]
    if starts[-1] != tail:
        starts.append(tail)
    windows = []
    for index, start in enumerate(starts):
        end = start + width
        left = bisect.bisect_left(timeline.times, start)
        right = bisect.bisect_left(timeline.times, end)
        if left == right:
            raise ValueError("A dense time window contains no native frame; clock-gap review required.")
        # Deliberately identical arithmetic to source decode_segment.
        start_f, end_f = float(start), float(end)
        spacing = (end_f - start_f) / 16
        targets = tuple(start_f + i * spacing for i in range(16))
        selected = []
        for target in targets:
            insert = bisect.bisect_left(timeline.source_float_times, target)
            choices = [i for i in (insert - 1, insert) if 0 <= i < len(timeline.times)]
            selected.append(min(choices, key=lambda i: (
                abs(timeline.source_float_times[i] - target), timeline.source_float_times[i],
            )))
        sampled = tuple(timeline.source_float_times[i] for i in selected)
        seen: set[int] = set()
        repeated = []
        for i in selected:
            repeated.append(i in seen)
            seen.add(i)
        windows.append(DenseWindow(
            index, start, end, left, right, tuple(selected), targets, sampled,
            tuple(repeated), tuple(t < start_f - 1e-6 or t >= end_f + 1e-6 for t in sampled),
        ))
    covered = np.zeros(len(timeline.times), dtype=np.int32)
    for window in windows:
        covered[window.support_start0:window.support_stop0] += 1
    if not np.all(covered > 0):
        raise ValueError("Dense windows leave native frames uncovered.")
    return tuple(windows)


def overlap_mean_probabilities(
    frame_count: int, windows: Sequence[DenseWindow], probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean stored float32 sigmoid probabilities in deterministic float64 order.

    The caller must supply probabilities, not logits. No sampled-index scatter,
    top-k pooling, per-video normalization, or smoothing is applied.
    """
    frame_count = _integer(frame_count, "Frame count")
    values = np.asarray(probabilities)
    if values.dtype != np.float32 or values.shape != (len(windows),):
        raise ValueError("Expected exactly one stored float32 probability per window.")
    if frame_count < 1 or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("Invalid frame count or window probability.")
    total = np.zeros(frame_count, dtype=np.float64)
    votes = np.zeros(frame_count, dtype=np.int32)
    for expected_index, (window, probability) in enumerate(zip(windows, values)):
        left, right = window.support_start0, window.support_stop0
        left = _integer(left, "Window support start")
        right = _integer(right, "Window support stop")
        _integer(window.index, "Window index")
        if window.index != expected_index or not 0 <= left < right <= frame_count:
            raise ValueError("Invalid window order or native support bounds.")
        total[left:right] += float(probability)
        votes[left:right] += 1
    if not np.all(votes > 0):
        raise ValueError("Missing native frame scores.")
    return total / votes, votes


def iter_verified_clips(
    path: str | Path, timeline: NativeTimeline, windows: Sequence[DenseWindow],
    *, rgb_sha256: np.ndarray, widths: Sequence[int], heights: Sequence[int],
) -> Iterator[dict]:
    """Sequential, bounded-pixel-memory input replay against a native audit.

    Every decoded clock and shape is checked; each selected RGB frame must have
    the audited SHA before the unchanged source crop. Consume to EOF before
    sealing predictions. This generator does not verify a raw-file identity;
    the execution gate must do that separately before and after model inference.
    """
    import av
    import torch
    from .data import _resize_and_center_crop

    n = len(timeline.pts)
    if rgb_sha256.dtype != np.uint8 or rgb_sha256.shape != (n, 32):
        raise ValueError("Expected the complete audited per-frame RGB SHA array.")
    if len(widths) != n or len(heights) != n or tuple(windows) != dense_windows(timeline):
        raise ValueError("Geometry or windows differ from the fixed timeline contract.")
    remaining = Counter(i for w in windows for i in set(w.selected_ordinals0))
    ready_at = [max(w.selected_ordinals0) for w in windows]
    if ready_at != sorted(ready_at):
        raise ValueError("Window samples are not in streaming order.")
    images = {}
    next_window = 0
    count = 0
    with av.open(str(path), mode="r") as container:
        primary = [s for s in container.streams.video if not (s.disposition.value & 1024)]
        if len(primary) != 1 or primary[0].index != container.streams.video[0].index:
            raise ValueError("Expected one footage stream, first as in the source loader; cover images allowed.")
        stream = primary[0]
        stream.codec_context.thread_count = 1
        for ordinal, frame in enumerate(container.decode(stream)):
            count += 1
            if ordinal >= n or frame.pts != timeline.pts[ordinal]:
                raise ValueError("Live decoded count or PTS differs from audited native input.")
            if frame.time_base is None or Fraction(frame.time_base) != timeline.time_bases[ordinal]:
                raise ValueError("Live decoded time base differs from audit.")
            if frame.is_corrupt or (frame.width, frame.height) != (int(widths[ordinal]), int(heights[ordinal])):
                raise ValueError("Corrupt frame or geometry differs from audit.")
            if ordinal in remaining:
                rgb = frame.to_ndarray(format="rgb24")
                actual = hashlib.sha256(rgb.tobytes(order="C")).digest()
                if actual != rgb_sha256[ordinal].tobytes():
                    raise ValueError("Selected live RGB identity differs from native audit.")
                tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
                images[ordinal] = _resize_and_center_crop(tensor, (224, 224))
            while next_window < len(windows) and ready_at[next_window] <= ordinal:
                window = windows[next_window]
                video = torch.stack([images[i] for i in window.selected_ordinals0], dim=1)
                yield {
                    "video": video, "window_index": window.index,
                    "clip_times": torch.tensor([float(window.start), float(window.end)], dtype=torch.float64),
                    "native_support0": (window.support_start0, window.support_stop0),
                    "sampled_ordinals0": torch.tensor(window.selected_ordinals0, dtype=torch.int64),
                    "sampled_frame_times": torch.tensor(window.sampled_times, dtype=torch.float64),
                    "requested_frame_times": torch.tensor(window.requested_times, dtype=torch.float64),
                    "repeated_frame_mask": torch.tensor(window.repeated, dtype=torch.bool),
                    "outside_interval_mask": torch.tensor(window.outside_interval, dtype=torch.bool),
                }
                for i in set(window.selected_ordinals0):
                    remaining[i] -= 1
                    if remaining[i] == 0:
                        del remaining[i]
                        del images[i]
                next_window += 1
    if count != n or next_window != len(windows) or remaining or images:
        raise ValueError("Live EOF count or emitted window inventory differs from native plan.")
