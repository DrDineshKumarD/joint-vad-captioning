"""Single-pass target-free windows for fixed external native-frame inference.

The existing video decoder remains authoritative. Image parents use identical
PIL RGB conversion and letterboxing while retaining only the latest 16 frames.
Every image is decoded exactly once; padding is explicitly invalid.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image
import torch

from .frame_data import window_start_indices
from .native_dense_data import (
    NativeFullFieldFrameDataset, NativeVideoWindowDataset, _window_result,
)
from .ped2_frame_data import resize_and_letterbox


def parent_windows(record, dataset_name):
    """Yield every fixed native window, fully consuming the audited parent."""
    if dataset_name == "Avenue":
        dataset = NativeVideoWindowDataset([record], {"frames": 16, "size": 224}, 16, 8)
        yield from dataset
        return
    if dataset_name != "ShanghaiTech":
        raise ValueError("Unknown fixed external dataset.")
    dataset = NativeFullFieldFrameDataset([record], {"frames": 16, "size": 224}, 16, 8,
                                        filename_index_base=0)
    checked = dataset.records[0]
    starts = window_start_indices(checked["frame_count"], 16, 8)
    ends = [min(start + 15, checked["frame_count"]) for start in starts]
    buffer, next_window, decoded = deque(maxlen=16), 0, 0
    for decoded, path in enumerate(checked["frame_paths"], 1):
        try:
            with Image.open(path) as image:
                if (getattr(image, "n_frames", 1) != 1
                        or image.size != (checked["width"], checked["height"])):
                    raise ValueError("Native image count or geometry differs from audited metadata.")
                image.load()
                pixels = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
            rgb = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
            buffer.append(resize_and_letterbox(rgb, (224, 224)))
        except Exception as error:
            raise RuntimeError(f"Native image decode failed for {checked['sample_id']} frame {decoded}: {error}") from error
        if next_window < len(ends) and decoded == ends[next_window]:
            start = starts[next_window]
            yield _window_result(checked, list(buffer)[-(decoded - start + 1):], start, decoded, 16)
            next_window += 1
    if decoded != checked["frame_count"] or next_window != len(starts):
        raise ValueError("Image parent did not cover all audited native frames/windows.")


def batches(windows, batch_size=4):
    """At most four ordered windows per batch; caller starts anew per parent."""
    if type(batch_size) is not int or batch_size != 4:
        raise ValueError("The fixed GPU batch size is four.")
    group = []
    for window in windows:
        group.append(window)
        if len(group) == batch_size:
            yield group
            group = []
    if group:
        yield group
