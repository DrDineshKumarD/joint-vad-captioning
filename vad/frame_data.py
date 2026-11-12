"""Target-free image-sequence inputs with native, one-based frame indices.

This adapter never opens annotation files or supplies training targets. Records
must be sanitized by the split-manifest producer. Iterating all windows decodes
all input frames; any failed decode or geometry mismatch raises an error. No FPS
is inferred, and frame positions must not be interpreted as seconds.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .data import _resize_and_center_crop


_IMAGE_EXTENSIONS = frozenset({".tif", ".tiff", ".bmp", ".png", ".jpg", ".jpeg"})
_FRAME_NAME = re.compile(r"(?:frame)?([0-9]+)", flags=re.IGNORECASE)
_REQUIRED_FIELDS = frozenset({
    "sample_id", "frame_paths", "frame_indices", "frame_count", "width", "height",
})
_OPTIONAL_FIELDS = frozenset({"source_split"})


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def numeric_frame_index(path: str | Path) -> int:
    """Parse names such as ``001.tif`` or ``frame001.bmp``; reject metadata.

    Only a numeric stem, optionally prefixed by ``frame``, is supported. Hidden
    files, AppleDouble files, zero indices, and non-image suffixes are rejected.
    Parsing does not open the file and does not establish that it is an input.
    """
    name = Path(path)
    match = _FRAME_NAME.fullmatch(name.stem)
    if name.name.startswith(".") or name.suffix.lower() not in _IMAGE_EXTENSIONS or match is None:
        raise ValueError(f"Not a supported numeric image-frame filename: {name.name}")
    return _positive_integer(int(match.group(1)), "Frame index")


def index_files(directory: str | Path, extensions: Sequence[str]) -> list[Path]:
    """Return absolute image paths ordered by unique, contiguous indices 1..N.

    Hidden files and suffixes outside the explicit allowlist are ignored. A
    matching visible file with an invalid name, repeated index, or gap fails.
    This function reads filenames only, never image pixels or annotations.
    """
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Frame directory does not exist: {root}")
    if isinstance(extensions, (str, bytes)) or not extensions:
        raise ValueError("extensions must be a nonempty sequence of image suffixes.")
    allowed = set()
    for suffix in extensions:
        if not isinstance(suffix, str):
            raise ValueError("Image suffixes must be strings.")
        normalized = suffix.lower() if suffix.startswith(".") else "." + suffix.lower()
        if normalized not in _IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image suffix: {suffix}")
        allowed.add(normalized)
    indexed = []
    for path in root.iterdir():
        if path.name.startswith(".") or not path.is_file() or path.suffix.lower() not in allowed:
            continue
        indexed.append((numeric_frame_index(path), path))
    indexed.sort(key=lambda pair: pair[0])
    if not indexed:
        raise ValueError(f"No matching image frames in {root}")
    indices = [index for index, _ in indexed]
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate numeric frame indices in {root}")
    if indices != list(range(1, len(indices) + 1)):
        raise ValueError(f"Frame indices must be contiguous from 1 in {root}")
    return [path for _, path in indexed]


def window_start_indices(frame_count: int, window_frames: int = 16, stride_frames: int = 8) -> list[int]:
    """Return deterministic one-based starts, including a last anchored window.

    The stride cannot exceed the window size, so every real frame is covered.
    A sequence shorter than one window has start 1 and is padded during loading.
    """
    count = _positive_integer(frame_count, "frame_count")
    width = _positive_integer(window_frames, "window_frames")
    stride = _positive_integer(stride_frames, "stride_frames")
    if stride > width:
        raise ValueError("stride_frames cannot exceed window_frames: coverage would have gaps.")
    if count <= width:
        return [1]
    last_start = count - width + 1
    starts = list(range(1, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


class FrameSequenceDataset(Dataset):
    """Decode complete frame windows without crossing a source sequence.

    Required record keys: sample_id, absolute frame_paths, frame_indices equal
    to 1..N, frame_count, width, height. The only optional key is source_split
    (train/val/test); all other fields are rejected, including references and
    labels. Geometry metadata is checked against each image when it is decoded.

    Only output geometry (size/frame_size) is taken from video_config. Optional
    frame-count aliases must agree with window_frames. Video timing options do
    not resample image sequences: windows use contiguous native frame indices.
    Pixels are RGB float32 in [0,1], with exactly the existing video adapter's
    aspect-preserving resize and center crop. Model normalization remains the
    caller's responsibility, as with decode_segment.

    Outputs include video [3,T,H,W], original_frame_indices [T], Boolean
    valid_frame_mask/repeated_frame_mask [T], inclusive clip_start_frame and
    clip_end_frame, and sample_id. Short windows repeat their last real frame;
    repeated indices are explicitly invalid padding. No time values are returned.
    """

    def __init__(
        self, records: Sequence[Mapping[str, Any]], video_config: Mapping[str, Any],
        window_frames: int = 16, stride_frames: int = 8,
    ):
        self.window_frames = _positive_integer(window_frames, "window_frames")
        self.stride_frames = _positive_integer(stride_frames, "stride_frames")
        window_start_indices(1, self.window_frames, self.stride_frames)
        if not isinstance(video_config, Mapping):
            raise ValueError("video_config must be a mapping.")
        for alias in ("frames", "sample_frames", "frames_per_clip"):
            if alias in video_config and _positive_integer(video_config[alias], alias) != self.window_frames:
                raise ValueError(f"{alias} must agree with window_frames.")
        size = video_config.get("size", video_config.get("frame_size", 224))
        if isinstance(size, int) and not isinstance(size, bool):
            self.size = (_positive_integer(size, "size"),) * 2
        elif isinstance(size, (tuple, list)) and len(size) == 2:
            self.size = tuple(_positive_integer(item, "size") for item in size)
        else:
            raise ValueError("Image size must be a positive integer or two positive integers.")
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise ValueError("records must be a sequence of sanitized input mappings.")
        self.records: list[dict[str, Any]] = []
        self._windows: list[tuple[int, int]] = []
        seen_ids: set[str] = set()
        seen_paths: set[Path] = set()
        for record_index, original in enumerate(records):
            if not isinstance(original, Mapping):
                raise ValueError("Every sequence record must be a mapping.")
            missing = _REQUIRED_FIELDS - original.keys()
            unexpected = original.keys() - (_REQUIRED_FIELDS | _OPTIONAL_FIELDS)
            if missing or unexpected:
                raise ValueError(
                    f"Invalid target-free record fields: missing={sorted(missing)}, "
                    f"unexpected={sorted(unexpected)}"
                )
            sample_id = original["sample_id"]
            if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in seen_ids:
                raise ValueError("sample_id must be a nonempty, unique string.")
            seen_ids.add(sample_id)
            count = _positive_integer(original["frame_count"], "frame_count")
            width = _positive_integer(original["width"], "width")
            height = _positive_integer(original["height"], "height")
            paths = original["frame_paths"]
            indices = original["frame_indices"]
            if not isinstance(paths, list) or len(paths) != count or not all(isinstance(p, str) for p in paths):
                raise ValueError("frame_paths must be a list of frame_count absolute path strings.")
            if not isinstance(indices, list) or any(type(i) is not int for i in indices) or indices != list(range(1, count + 1)):
                raise ValueError("frame_indices must equal the integer list 1..frame_count.")
            parsed = [Path(path) for path in paths]
            if any(not path.is_absolute() or not path.is_file() for path in parsed):
                raise ValueError("All frame paths must be absolute paths to existing files.")
            if len({path.parent for path in parsed}) != 1:
                raise ValueError("A sequence cannot combine frames from different directories.")
            if [numeric_frame_index(path) for path in parsed] != indices:
                raise ValueError("Frame filenames and frame_indices disagree.")
            canonical = {path.resolve() for path in parsed}
            if len(canonical) != count or canonical & seen_paths:
                raise ValueError("Input frame paths cannot be repeated within or across sequences.")
            seen_paths.update(canonical)
            record = {
                "sample_id": sample_id, "frame_paths": tuple(parsed),
                "frame_indices": tuple(indices), "frame_count": count,
                "width": width, "height": height,
            }
            if "source_split" in original:
                if original["source_split"] not in ("train", "val", "test"):
                    raise ValueError("source_split must be train, val, or test.")
                record["source_split"] = original["source_split"]
            self.records.append(record)
            self._windows.extend(
                (record_index, start) for start in window_start_indices(count, self.window_frames, self.stride_frames)
            )

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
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
                frames.append(_resize_and_center_crop(rgb, self.size))
            except Exception as error:
                raise RuntimeError(f"Frame decode failed for {record['sample_id']} frame {frame_index}: {path}: {error}") from error
        real_count = len(frames)
        padding = self.window_frames - real_count
        frames.extend([frames[-1]] * padding)
        output = {
            "video": torch.stack(frames, dim=1),
            "original_frame_indices": torch.tensor(actual_indices + [end] * padding, dtype=torch.int64),
            "valid_frame_mask": torch.tensor([True] * real_count + [False] * padding, dtype=torch.bool),
            "repeated_frame_mask": torch.tensor([False] * real_count + [True] * padding, dtype=torch.bool),
            "clip_start_frame": start, "clip_end_frame": end,
            "sample_id": record["sample_id"],
        }
        if "source_split" in record:
            output["source_split"] = record["source_split"]
        return output
