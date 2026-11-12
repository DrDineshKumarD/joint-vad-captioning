"""Target-free native-order video and image windows for external datasets.

Videos are decoded once, sequentially in decoder-output order. Native indices are
1..N and never derived from FPS, header frame counts, seeking, or annotations.
Consume the complete iterator: its final count check is part of the contract.
Only one transformed window is retained per parent, without copying datasets.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
import re

import av
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .frame_data import _positive_integer, window_start_indices
from .ped2_frame_data import Ped2FullFieldDataset, resize_and_letterbox


VIDEO_FIELDS = frozenset({"sample_id", "video_path", "frame_count", "width", "height"})
OPTIONAL_FIELDS = frozenset({"source_split"})


def _geometry_options(video_config, window_frames, stride_frames):
    window_start_indices(1, window_frames, stride_frames)
    if not isinstance(video_config, Mapping):
        raise ValueError("video_config must be a mapping.")
    allowed = {"size", "frame_size", "frames", "sample_frames", "frames_per_clip"}
    if set(video_config) - allowed:
        raise ValueError("Dense native inputs accept geometry options only, without time resampling.")
    for alias in ("frames", "sample_frames", "frames_per_clip"):
        if alias in video_config and _positive_integer(video_config[alias], alias) != window_frames:
            raise ValueError("Configured frame count must equal window_frames.")
    if "size" in video_config and "frame_size" in video_config and video_config["size"] != video_config["frame_size"]:
        raise ValueError("Output size aliases disagree.")
    size = video_config.get("size", video_config.get("frame_size", 224))
    if type(size) is int:
        return (_positive_integer(size, "size"),) * 2
    if isinstance(size, (list, tuple)) and len(size) == 2:
        return tuple(_positive_integer(x, "size") for x in size)
    raise ValueError("Output size must be a positive integer or two positive integers.")


def _record_base(original, required, seen_ids):
    if not isinstance(original, Mapping):
        raise ValueError("Every target-free input record must be a mapping.")
    if set(original) - (required | OPTIONAL_FIELDS) or required - set(original):
        raise ValueError("Invalid target-free record fields; labels and reference paths are forbidden.")
    sample_id = original["sample_id"]
    if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in seen_ids:
        raise ValueError("Input sample_id must be a unique nonempty string.")
    seen_ids.add(sample_id)
    result = {"sample_id": sample_id}
    for name in ("frame_count", "width", "height"):
        result[name] = _positive_integer(original[name], name)
    if "source_split" in original:
        if original["source_split"] not in ("train", "val", "test"):
            raise ValueError("source_split must be train, val, or test.")
        result["source_split"] = original["source_split"]
    return result


def _window_result(record, frames, start, end, window_frames):
    real_count = end - start + 1
    if len(frames) != real_count:
        raise RuntimeError("Decoded window does not match its native frame interval.")
    padding = window_frames - real_count
    padded = list(frames) + [frames[-1]] * padding
    result = {
        "video": torch.stack(padded, dim=1),
        "original_frame_indices": torch.tensor(list(range(start, end + 1)) + [end] * padding, dtype=torch.int64),
        "valid_frame_mask": torch.tensor([True] * real_count + [False] * padding, dtype=torch.bool),
        "repeated_frame_mask": torch.tensor([False] * real_count + [True] * padding, dtype=torch.bool),
        "clip_start_frame": start, "clip_end_frame": end, "sample_id": record["sample_id"],
    }
    if "source_split" in record:
        result["source_split"] = record["source_split"]
    return result


class NativeVideoWindowDataset(IterableDataset):
    """Sequential full-field video windows with bounded memory and exact counts.

    Input records contain only sample_id, video_path, frame_count, width, height,
    and optional source_split. frame_count must come from complete decode, not
    the container header. Source byte hashes are verified by the package caller.
    Exact PTS are retained separately in preparation audits. A malformed source
    clock never causes sorting, frame insertion, dropping, or interpolation here.
    Workers partition complete parents, never frames. No duration or FPS option
    is accepted. Short parents alone repeat their last frame as invalid padding.
    """

    def __init__(self, records, video_config, window_frames=16, stride_frames=8):
        super().__init__()
        self.window_frames = _positive_integer(window_frames, "window_frames")
        self.stride_frames = _positive_integer(stride_frames, "stride_frames")
        self.size = _geometry_options(video_config, self.window_frames, self.stride_frames)
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise ValueError("records must be a sequence of target-free input mappings.")
        self.records = []
        seen_ids, seen_paths = set(), set()
        for original in records:
            record = _record_base(original, VIDEO_FIELDS, seen_ids)
            if not isinstance(original["video_path"], str):
                raise ValueError("video_path must be an absolute file path string.")
            path = Path(original["video_path"])
            if not path.is_absolute() or not path.is_file() or path.resolve() in seen_paths:
                raise ValueError("Video paths must exist, be absolute, and not alias another input.")
            seen_paths.add(path.resolve())
            record["video_path"] = str(path.resolve())
            self.records.append(record)
        self.window_count = sum(len(window_start_indices(row["frame_count"], self.window_frames,
                                                         self.stride_frames)) for row in self.records)

    def __len__(self):
        return self.window_count

    def _parent_windows(self, record):
        starts = window_start_indices(record["frame_count"], self.window_frames, self.stride_frames)
        ends = [min(start + self.window_frames - 1, record["frame_count"]) for start in starts]
        buffer = deque(maxlen=self.window_frames)
        next_window, decoded = 0, 0
        try:
            with av.open(record["video_path"]) as container:
                if len(container.streams.video) != 1:
                    raise ValueError("Exactly one video stream is required.")
                stream = container.streams.video[0]
                stream.thread_count = 1
                for decoded, frame in enumerate(container.decode(stream), 1):
                    if decoded > record["frame_count"]:
                        raise ValueError("More frames decoded than the audited native frame count.")
                    if (frame.width, frame.height) != (record["width"], record["height"]):
                        raise ValueError("Decoded geometry disagrees with native input metadata.")
                    pixels = frame.to_ndarray(format="rgb24")
                    rgb = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float().div_(255.0)
                    buffer.append(resize_and_letterbox(rgb, self.size))
                    if next_window < len(ends) and decoded == ends[next_window]:
                        start = starts[next_window]
                        yield _window_result(record, list(buffer)[-(decoded - start + 1):],
                                             start, decoded, self.window_frames)
                        next_window += 1
                if decoded != record["frame_count"] or next_window != len(starts):
                    raise ValueError("Complete decoded frame count differs from the audited native sequence.")
        except Exception as error:
            raise RuntimeError(f"Native video decode failed for {record['sample_id']}: {error}") from error

    def __iter__(self):
        worker = get_worker_info()
        for index, record in enumerate(self.records):
            if worker is None or index % worker.num_workers == worker.id:
                yield from self._parent_windows(record)


class NativeFullFieldFrameDataset(Ped2FullFieldDataset):
    """Full-field images with a declared, never guessed filename index base.

    Native indices are always 1..N. filename_index_base=0 explicitly maps
    ShanghaiTech's 000.jpg..(N-1).jpg into those native positions. This changes
    neither file order nor reference-array positions. Labels are not accepted.
    The inherited frozen full-field decoder checks each actual pixel geometry.
    """

    def __init__(self, records, video_config, window_frames=16, stride_frames=8, *, filename_index_base):
        if type(filename_index_base) is not int or filename_index_base not in (0, 1):
            raise ValueError("Declare filename_index_base as exactly 0 or 1.")
        self.filename_index_base = filename_index_base
        self.window_frames = _positive_integer(window_frames, "window_frames")
        self.stride_frames = _positive_integer(stride_frames, "stride_frames")
        self.size = _geometry_options(video_config, self.window_frames, self.stride_frames)
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise ValueError("records must be a sequence of target-free input mappings.")
        self.records, self._windows = [], []
        seen_ids, seen_paths = set(), set()
        required = (VIDEO_FIELDS - {"video_path"}) | {"frame_paths", "frame_indices"}
        for record_index, original in enumerate(records):
            record = _record_base(original, required, seen_ids)
            count = record["frame_count"]
            paths, indices = original["frame_paths"], original["frame_indices"]
            if (not isinstance(paths, list) or len(paths) != count
                    or not all(isinstance(path, str) for path in paths)):
                raise ValueError("frame_paths must contain exactly frame_count absolute path strings.")
            if (not isinstance(indices, list) or any(type(i) is not int for i in indices)
                    or indices != list(range(1, count + 1))):
                raise ValueError("Native frame_indices must equal integer positions 1..N.")
            parsed = [Path(path) for path in paths]
            if any(not path.is_absolute() or not path.is_file() for path in parsed):
                raise ValueError("Every input image must be an absolute existing path.")
            if len({path.parent.resolve() for path in parsed}) != 1:
                raise ValueError("A parent cannot combine image frames from different directories.")
            filename_indices = []
            for path in parsed:
                if (path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
                        or not re.fullmatch(r"[0-9]+", path.stem)):
                    raise ValueError("Expected numeric image-frame filenames without hidden metadata.")
                filename_indices.append(int(path.stem))
            if filename_indices != list(range(filename_index_base, count + filename_index_base)):
                raise ValueError("Contiguous filename indices disagree with the explicitly declared base.")
            canonical = {path.resolve() for path in parsed}
            if len(canonical) != count or canonical & seen_paths:
                raise ValueError("Image paths cannot repeat or alias within or across parents.")
            seen_paths.update(canonical)
            record.update(frame_paths=tuple(parsed), frame_indices=tuple(indices))
            self.records.append(record)
            self._windows.extend((record_index, start) for start in
                                 window_start_indices(count, self.window_frames, self.stride_frames))
