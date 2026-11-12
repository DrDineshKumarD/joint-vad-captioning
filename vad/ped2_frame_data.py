"""Target-free full-field Ped2 windows with explicit deterministic letterboxing.

The original frame adapter is preserved because prior checks pinned its bytes.
Record validation and window indexing come from that adapter; this subclass
only replaces per-frame decoding's spatial transform. Native temporal indices,
short-window padding, source splits, and all output fields are unchanged.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .frame_data import FrameSequenceDataset


SPATIAL_POLICY = {
    "name": "full_field_letterbox_v1",
    "size": [224, 224],
    "resize": "bilinear",
    "align_corners": False,
    "antialias": True,
    "dimension_rounding": "floor(scaled_dimension + 0.5)",
    "padding_value": 0.0,
    "padding_alignment": "center; odd extra pixel on right or bottom",
    "cropping": False,
}


def letterbox_geometry(width: int, height: int, size: tuple[int, int]):
    """Return resized (height,width) and F.pad (left,right,top,bottom)."""
    if (type(width) is not int or type(height) is not int or min(width, height) < 1
            or not isinstance(size, (tuple, list)) or len(size) != 2
            or any(type(item) is not int or item < 1 for item in size)):
        raise ValueError("Input and target dimensions must be positive integers.")
    target_h, target_w = size
    scale = min(target_w / width, target_h / height)
    resized_w = min(target_w, max(1, math.floor(width * scale + 0.5)))
    resized_h = min(target_h, max(1, math.floor(height * scale + 0.5)))
    horizontal, vertical = target_w - resized_w, target_h - resized_h
    left, top = horizontal // 2, vertical // 2
    return (resized_h, resized_w), (left, horizontal - left, top, vertical - top)


def resize_and_letterbox(rgb: torch.Tensor, size: tuple[int, int]):
    """Resize the complete RGB field and pad black; never crop input edges."""
    if (rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != torch.float32
            or not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1):
        raise ValueError("Expected finite RGB float32 [3,H,W] pixels within [0,1].")
    resized, padding = letterbox_geometry(rgb.shape[2], rgb.shape[1], size)
    pixels = F.interpolate(rgb.unsqueeze(0), size=resized, mode="bilinear",
                           align_corners=False, antialias=True)[0]
    return F.pad(pixels, padding, mode="constant", value=0.0)


class Ped2FullFieldDataset(FrameSequenceDataset):
    """Keep complete spatial input fields and the inherited temporal contract."""

    def __getitem__(self, index):
        # The inherited adapter has no transform hook. Keep this narrow decode
        # override explicit instead of changing its pinned implementation.
        record_index, start = self._windows[index]
        record = self.records[record_index]
        end = min(start + self.window_frames - 1, record["frame_count"])
        actual_indices = list(range(start, end + 1))
        frames = []
        for frame_index in actual_indices:
            path = record["frame_paths"][frame_index - 1]
            try:
                with Image.open(path) as image:
                    if getattr(image, "n_frames", 1) != 1:
                        raise ValueError("Expected a single-frame image, not a multi-page image.")
                    if image.size != (record["width"], record["height"]):
                        raise ValueError("Decoded image dimensions disagree with sequence metadata.")
                    image.load()
                    pixels = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
                rgb = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
                frames.append(resize_and_letterbox(rgb, self.size))
            except Exception as error:
                raise RuntimeError(
                    f"Frame decode failed for {record['sample_id']} frame {frame_index}: {path}: {error}"
                ) from error
        real_count = len(frames)
        padding = self.window_frames - real_count
        frames.extend([frames[-1]] * padding)
        result = {
            "video": torch.stack(frames, dim=1),
            "original_frame_indices": torch.tensor(actual_indices + [end] * padding, dtype=torch.int64),
            "valid_frame_mask": torch.tensor([True] * real_count + [False] * padding, dtype=torch.bool),
            "repeated_frame_mask": torch.tensor([False] * real_count + [True] * padding, dtype=torch.bool),
            "clip_start_frame": start, "clip_end_frame": end, "sample_id": record["sample_id"],
        }
        if "source_split" in record:
            result["source_split"] = record["source_split"]
        return result
