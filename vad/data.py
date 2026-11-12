"""Split-checked, PTS-based video datasets for UCF-Crime + UCA.

No test-scoring reference manifest is parsed by DatasetBundle. Test entries in
the assignment registry are stripped to membership metadata. Captions are textual supervision,
and their intervals are never used as temporal anomaly ground truth. Video-level
detection labels remain one label per video bag, not one per clip.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import av
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .tokenizer import WordTokenizer


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}, line {number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object in {path}, line {number}")
            records.append(record)
    return records


class DatasetBundle:
    """Load only sanctioned manifests and reject changed or overlapping splits.

    Hashing test reference *files* verifies package integrity, but their contents
    are never parsed or exposed here. Original raw captions are likewise unused.
    """

    MANIFESTS = {
        "detection_train": "detection/train.jsonl",
        "detection_val": "detection/val.jsonl",
        "normal_train": "reconstruction/train_normal.jsonl",
        "normal_val": "reconstruction/val_normal.jsonl",
        "caption_train": "captions/train_supervision.jsonl",
        "caption_val": "captions/val_references.jsonl",
        "test_inputs": "inputs/test.jsonl",
        "test_unique_inputs": "inputs/test_unique_content.jsonl",
    }
    CONFIG_ALIASES = {
        "detection_train": "detection_train",
        "detection_validation": "detection_val",
        "reconstruction_train": "normal_train",
        "reconstruction_validation": "normal_val",
        "caption_train": "caption_train",
        "caption_validation_references": "caption_val",
        "test_inputs": "test_inputs",
        "test_unique_content_inputs": "test_unique_inputs",
        **{key: key for key in MANIFESTS},
    }
    TEST_INPUT_FIELDS = {
        "sample_id", "video_path", "video_bytes", "decoded_frames", "fps", "duration_seconds"
    }
    TEST_ASSIGNMENT_FIELDS = TEST_INPUT_FIELDS | {
        "video_id", "content_group", "canonical_video_id", "split", "official_ucf_split",
        "is_content_canonical", "detection_eligible", "caption_video_eligible",
    }

    def __init__(self, config: dict[str, Any]):
        settings = config["dataset"]
        self.root = Path(settings["split_root"]).expanduser().resolve()
        for key, value in settings.get("manifests_relative_to_split_root", {}).items():
            name = self.CONFIG_ALIASES.get(key)
            if name is None or str(value) != self.MANIFESTS[name]:
                raise ValueError(f"Unsupported or unsafe manifest override: {key}={value}")
        if settings.get("test_references_allowed_in_training", False):
            raise ValueError("Test references cannot be enabled for training.")
        if settings.get("caption_intervals_are_anomaly_labels", False):
            raise ValueError("Caption intervals are not temporal anomaly labels.")
        hash_path = self.root / "package_hashes.json"
        self.package_hashes_sha256 = file_sha256(hash_path)
        self.package_hashes = json.loads(hash_path.read_text(encoding="utf-8"))
        for relative, expected in self.package_hashes.items():
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("A package hash path escapes the split directory.")
            if not path.is_file() or file_sha256(path) != expected:
                raise ValueError(f"Split package integrity failed: {relative}")
        required = set(self.MANIFESTS.values()) | {
            "protocol.json", "summary.json", "assignments/all_videos.jsonl",
            "audit/exact_content_duplicate_groups.json",
        }
        if not required <= self.package_hashes.keys():
            raise ValueError("The package hash registry is missing required split files.")
        self.protocol = json.loads((self.root / "protocol.json").read_text(encoding="utf-8"))
        self.summary = json.loads((self.root / "summary.json").read_text(encoding="utf-8"))
        if self.protocol.get("protocol") != "ucf_aligned_v1":
            raise ValueError("This loader expects the reviewed ucf_aligned_v1 protocol.")
        for name, relative in self.MANIFESTS.items():
            setattr(self, name, read_jsonl(self.root / relative))
        assignments = read_jsonl(self.root / "assignments/all_videos.jsonl")
        self.assignments = {
            record["sample_id"]: (
                {key: value for key, value in record.items() if key in self.TEST_ASSIGNMENT_FIELDS}
                if record["split"] == "test" else record
            )
            for record in assignments
        }
        if len(self.assignments) != len(assignments):
            raise ValueError("The assignment registry contains duplicate sample IDs.")
        del assignments
        self._validate_membership(settings)
        # Changed duplicate candidates can invalidate the reviewed leakage audit,
        # even when their file sizes are unchanged. Rehash these 42 small files.
        duplicate_groups = json.loads(
            (self.root / "audit/exact_content_duplicate_groups.json").read_text(encoding="utf-8")
        )
        checked = 0
        for group in duplicate_groups:
            for record in group["videos"]:
                if file_sha256(record["video_path"]) != group["sha256"]:
                    raise ValueError(f"Audited duplicate content changed: {record['video_path']}")
                checked += 1
        self.integrity = {
            "protocol": self.protocol["protocol"],
            "package_hashes_sha256": self.package_hashes_sha256,
            "package_files_verified": len(self.package_hashes),
            "duplicate_video_hashes_verified": checked,
            "counts": {name: len(getattr(self, name)) for name in self.MANIFESTS},
            "cross_split_sample_id_overlap": 0,
            "cross_split_exact_content_overlap": 0,
            "caption_train_manifest_sha256": self.package_hashes[self.MANIFESTS["caption_train"]],
            "scope": "Reviewed exact-byte duplicates and parent-video assignments; camera/event/re-encoded overlap is not established.",
        }

    def _validate_membership(self, settings: dict[str, Any]) -> None:
        partitions = {
            "train": self.detection_train,
            "val": self.detection_val,
            "test": self.test_inputs,
        }
        sample_sets: dict[str, set[str]] = {}
        content_sets: dict[str, set[str]] = {}
        for split, rows in partitions.items():
            expected = self.summary["detection_video_counts"][split]
            if len(rows) != expected:
                raise ValueError(f"{split} video count differs from split summary.")
            ids = [row["sample_id"] for row in rows]
            if len(set(ids)) != len(ids):
                raise ValueError(f"Duplicate sample IDs within {split}.")
            sample_sets[split] = set(ids)
            content_sets[split] = set()
            for row in rows:
                parent = self.assignments.get(row["sample_id"])
                if parent is None or parent["split"] != split:
                    raise ValueError("Video manifest and parent split assignment disagree.")
                if row["video_path"] != parent["video_path"]:
                    raise ValueError("Video path differs from its assigned parent.")
                if split != "test" and (not row.get("detection_eligible") or not row.get("is_content_canonical")):
                    raise ValueError("An excluded content alias entered training/validation.")
                if split == "test" and set(row) != self.TEST_INPUT_FIELDS:
                    raise ValueError("Test inputs contain unexpected fields or ground truth.")
                if split != "test" and row.get("binary_label") not in (0, 1):
                    raise ValueError("Detection label must be a binary video-level label.")
                path = Path(row["video_path"])
                if not path.is_file() or path.stat().st_size != row["video_bytes"]:
                    raise ValueError(f"Video file missing or size changed: {path}")
                if not math.isfinite(float(row["duration_seconds"])) or float(row["duration_seconds"]) <= 0:
                    raise ValueError(f"Invalid video duration: {path}")
                content_sets[split].add(parent["content_group"])
        for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
            if sample_sets[first] & sample_sets[second] or content_sets[first] & content_sets[second]:
                raise ValueError(f"Data leakage between {first} and {second}.")
        for key, expected in settings.get("expected_detection_counts", {}).items():
            split = "val" if key == "validation" else key
            if split not in partitions or len(partitions[split]) != expected:
                raise ValueError("Configured detection counts disagree with frozen manifests.")
        for split, rows in (("train", self.normal_train), ("val", self.normal_val)):
            if len(rows) != self.summary["normal_video_counts"][split]:
                raise ValueError("Normal-only subset count disagrees with summary.")
            ids = {row["sample_id"] for row in rows}
            expected = {row["sample_id"] for row in partitions[split] if row["binary_label"] == 0}
            if ids != expected or len(ids) != len(rows) or any(row.get("binary_label") != 0 for row in rows):
                raise ValueError("Reconstruction subset is not exactly normal parent videos.")
            if any(row != self.assignments[row["sample_id"]] for row in rows):
                raise ValueError("Normal reconstruction record differs from assigned parent.")
        annotation_ids = set()
        for split, rows in (("train", self.caption_train), ("val", self.caption_val)):
            if len(rows) != self.summary["active_caption_counts"][split]:
                raise ValueError("Active caption count disagrees with summary.")
            for row in rows:
                parent = self.assignments.get(row["sample_id"])
                if parent is None or row["sample_id"] not in sample_sets[split] or row["split"] != split:
                    raise ValueError("Caption is assigned to a different parent split.")
                if row["video_path"] != parent["video_path"] or row["content_group"] != parent["content_group"]:
                    raise ValueError("Caption path/content differs from assigned parent.")
                if not row.get("eligible_for_active_caption_manifest") or row.get("validation_flags") or row.get("exclusion_reasons"):
                    raise ValueError("A withheld caption entered an active manifest.")
                expected_use = "training_supervision" if split == "train" else "evaluation_reference_only"
                if row.get("annotation_use") != expected_use:
                    raise ValueError("Caption use differs from the train/validation protocol.")
                start, end = float(row["start_seconds"]), float(row["end_seconds"])
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                    raise ValueError("Caption has an invalid reference interval.")
                if row["annotation_id"] in annotation_ids:
                    raise ValueError("Caption annotation reused across splits.")
                annotation_ids.add(row["annotation_id"])
        unique_ids = {row["sample_id"] for row in self.test_unique_inputs}
        unique_groups = {self.assignments[key]["content_group"] for key in unique_ids}
        if not unique_ids <= sample_sets["test"] or len(unique_ids) != len(self.test_unique_inputs):
            raise ValueError("Unique test inputs contain unexpected sample IDs.")
        if len(unique_groups) != len(unique_ids) or len(unique_ids) != self.summary["unique_content_counts"]["test"]:
            raise ValueError("Unique test content view is inconsistent.")
        if any(set(row) != self.TEST_INPUT_FIELDS for row in self.test_unique_inputs):
            raise ValueError("Unique test inputs contain unexpected fields.")


def _video_options(options: dict[str, Any]) -> tuple[int, tuple[int, int], float, int]:
    frames = int(options.get("frames", options.get("sample_frames", options.get("frames_per_clip", 16))))
    size = options.get("size", options.get("frame_size", 224))
    size = (int(size), int(size)) if isinstance(size, int) else tuple(int(value) for value in size)
    if len(size) != 2 or min(size) < 1 or frames < 1:
        raise ValueError("Invalid clip frame count or image dimensions.")
    sampling_fps = options.get("clip_fps", options.get("sampling_fps"))
    if sampling_fps is not None and float(sampling_fps) <= 0:
        raise ValueError("Clip sampling FPS must be positive.")
    seconds = float(options.get("clip_seconds", frames / float(sampling_fps) if sampling_fps else 2.0))
    bags = int(options.get("bag_clips", 4))
    if not math.isfinite(seconds) or seconds <= 0 or bags < 1:
        raise ValueError("Clip duration and bag size must be positive.")
    return frames, size, seconds, bags


def _frame_time(frame: av.VideoFrame, stream: av.video.stream.VideoStream, origin: float) -> float:
    if frame.pts is None:
        raise ValueError("Video frame has no presentation timestamp; FPS fallback is disallowed.")
    time_base = frame.time_base or stream.time_base
    if time_base is None:
        raise ValueError("Video stream has no timestamp time base.")
    return float(frame.pts * time_base) - origin


def _nearest_frame(container, stream, origin: float, target: float):
    container.seek(int((target + origin) / float(stream.time_base)), stream=stream, backward=True, any_frame=False)
    previous = None
    for frame in container.decode(stream):
        timestamp = _frame_time(frame, stream, origin)
        if timestamp >= target:
            if previous is not None and target - previous[0] <= timestamp - target:
                return previous
            return timestamp, frame
        previous = (timestamp, frame)
    if previous is None:
        raise ValueError(f"No decodable frame at requested time {target:.6f}s")
    return previous


def _resize_and_center_crop(rgb: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Keep the image's aspect ratio, then crop consistently across clip frames.

    For a 224x224 output this resizes the shorter image side to 256 pixels and
    takes the centered 224x224 crop. Rectangular targets use the same 256/224
    margin after resizing to cover both requested dimensions. There is no
    horizontal flip, which could contradict direction words in UCA captions.
    """
    height, width = rgb.shape[-2:]
    target_height, target_width = size
    scale = max(target_height / height, target_width / width) * (256.0 / 224.0)
    resized_height = max(target_height, math.ceil(height * scale))
    resized_width = max(target_width, math.ceil(width * scale))
    resized = F.interpolate(
        rgb.unsqueeze(0), size=(resized_height, resized_width),
        mode="bilinear", align_corners=False, antialias=True,
    ).squeeze(0)
    top = (resized_height - target_height) // 2
    left = (resized_width - target_width) // 2
    return resized[:, top:top + target_height, left:left + target_width].contiguous()


def decode_segment(
    path: str | Path, start: float, end: float, num_frames: int, image_size: int | tuple[int, int]
) -> dict[str, torch.Tensor]:
    """Sample nearest video PTS to evenly spaced requested times.

    Targets exclude the right interval endpoint. Consecutive targets use one
    bounded decode; widely separated targets seek individually rather than
    decoding a whole long caption interval. Short/low-rate segments repeat the
    nearest actual frame and expose repetition and interval masks explicitly.
    """
    start, end = float(start), float(end)
    size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
    if len(size) != 2 or min(size) < 1 or num_frames < 1 or not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError("Invalid decoding interval or number of frames.")
    try:
        with av.open(str(path), mode="r") as container:
            if not container.streams.video:
                raise ValueError("Media contains no video stream.")
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            if stream.time_base is None:
                raise ValueError("Video stream has no presentation timestamp time base.")
            if stream.start_time is not None:
                origin = float(stream.start_time * stream.time_base)
            else:
                first = next(container.decode(stream), None)
                if first is None or first.pts is None:
                    raise ValueError("Cannot establish the video's presentation timestamp origin.")
                origin = float(first.pts * (first.time_base or stream.time_base))
            spacing = (end - start) / num_frames
            targets = [start + index * spacing for index in range(num_frames)]
            selected = []
            if spacing > 0.5:
                selected = [_nearest_frame(container, stream, origin, target) for target in targets]
            else:
                container.seek(int((start + origin) / float(stream.time_base)), stream=stream, backward=True, any_frame=False)
                candidates = []
                previous = None
                for frame in container.decode(stream):
                    timestamp = _frame_time(frame, stream, origin)
                    if timestamp < start:
                        previous = (timestamp, frame)
                        continue
                    if not candidates and previous is not None:
                        candidates.append(previous)
                    candidates.append((timestamp, frame))
                    if timestamp >= targets[-1]:
                        break
                if not candidates and previous is not None:
                    candidates.append(previous)
                if not candidates:
                    raise ValueError("No decodable frames for requested interval.")
                times = [candidate[0] for candidate in candidates]
                if any(right < left for left, right in zip(times, times[1:])):
                    raise ValueError("Decoded frame presentation timestamps are not monotonic.")
                for target in targets:
                    right = bisect.bisect_left(times, target)
                    choices = [index for index in (right - 1, right) if 0 <= index < len(times)]
                    closest = min(choices, key=lambda index: (abs(times[index] - target), times[index]))
                    selected.append(candidates[closest])
            # Require some actual media in the reference interval. A stale interval
            # beyond EOF must not silently produce sixteen copies of the last frame.
            if not any(start - 1e-6 <= timestamp < end + 1e-6 for timestamp, _ in selected):
                raise ValueError("Requested interval contains no sampled media; verify annotation timing.")
            cache = {}
            images = []
            sampled_times = []
            repeated = []
            seen = set()
            for timestamp, frame in selected:
                if timestamp not in cache:
                    rgb = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1).float().div_(255.0)
                    cache[timestamp] = _resize_and_center_crop(rgb, size)
                images.append(cache[timestamp])
                sampled_times.append(timestamp)
                repeated.append(timestamp in seen)
                seen.add(timestamp)
            return {
                "video": torch.stack(images, dim=1),
                "sampled_frame_times": torch.tensor(sampled_times, dtype=torch.float64),
                "requested_frame_times": torch.tensor(targets, dtype=torch.float64),
                "repeated_frame_mask": torch.tensor(repeated, dtype=torch.bool),
                "outside_interval_mask": torch.tensor(
                    [time < start - 1e-6 or time >= end + 1e-6 for time in sampled_times], dtype=torch.bool
                ),
            }
    except Exception as error:
        raise RuntimeError(f"Video decode failed for {path} [{start:.6f}, {end:.6f}]s: {error}") from error


class _EpochDataset(Dataset):
    def __init__(self, records: list[dict], video_config: dict, training: bool, seed: int):
        self.records = list(records)
        self.video_config = dict(video_config)
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0
        self.frames, self.size, self.clip_seconds, self.bag_clips = _video_options(video_config)

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        # Recreate non-persistent DataLoader workers each epoch so this value is
        # inherited correctly. Avoid dependence on Python's randomized hash().
        self.epoch = int(epoch)

    def _random(self, index: int, sample_id: str) -> random.Random:
        value = f"{self.seed}|{self.epoch if self.training else 0}|{sample_id}|{index}|{type(self).__name__}"
        seed = int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")
        return random.Random(seed)

    @staticmethod
    def _duration(record: dict) -> float:
        duration = float(record["duration_seconds"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid parent video duration.")
        return duration


class NormalVideoDataset(_EpochDataset):
    def __init__(self, records: list[dict], video_config: dict, training: bool, seed: int):
        super().__init__(records, video_config, training, seed)
        expected_split = "train" if training else "val"
        if any(record.get("binary_label") != 0 or record.get("split") != expected_split for record in records):
            raise ValueError("Normal reconstruction requires normal videos in the requested train/val split.")

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        duration = self._duration(record)
        seconds = min(self.clip_seconds, duration)
        room = max(duration - seconds, 0.0)
        start = self._random(index, record["sample_id"]).uniform(0, room) if self.training else room / 2
        result = decode_segment(record["video_path"], start, start + seconds, self.frames, self.size)
        result.update({
            "sample_id": record["sample_id"], "path": record["video_path"],
            "start_seconds": start, "end_seconds": start + seconds,
        })
        return result


class CaptionDataset(_EpochDataset):
    def __init__(
        self, records: list[dict], tokenizer: WordTokenizer, video_config: dict, training: bool, seed: int
    ):
        super().__init__(records, video_config, training, seed)
        self.tokenizer = tokenizer
        self.max_length = int(video_config.get("max_caption_length", video_config.get("max_length", 64)))
        expected_split = "train" if training else "val"
        if any(record.get("split") != expected_split or not record.get("eligible_for_active_caption_manifest") for record in records):
            raise ValueError("Caption loader requires eligible references in the requested train/val split.")

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        start, end = float(record["start_seconds"]), float(record["end_seconds"])
        # Preserve the whole caption reference interval: a random two-second crop
        # can remove the event described by a longer caption and corrupt its target.
        result = decode_segment(record["video_path"], start, end, self.frames, self.size)
        tokens = torch.tensor(self.tokenizer.encode(record["caption"], self.max_length), dtype=torch.long)
        result.update({
            "tokens": tokens, "attention_mask": tokens.ne(self.tokenizer.pad_id),
            "sample_id": record["sample_id"], "annotation_id": record["annotation_id"],
            "path": record["video_path"], "start_seconds": start, "end_seconds": end,
        })
        return result


class DetectionBagDataset(_EpochDataset):
    def __init__(self, records: list[dict], video_config: dict, training: bool, seed: int):
        super().__init__(records, video_config, training, seed)
        if training and any(record.get("split") != "train" or record.get("binary_label") not in (0, 1) for record in records):
            raise ValueError("Detection training requires only labeled training videos.")
        if not training and any(record.get("split") not in (None, "val") for record in records):
            raise ValueError("Detection evaluation accepts validation records or sanitized test inputs.")
        presence = {"binary_label" in record for record in records}
        if len(presence) > 1:
            raise ValueError("Do not mix labeled validation records and unlabeled test inputs.")

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        duration = self._duration(record)
        width = duration / self.bag_clips
        random_source = self._random(index, record["sample_id"])
        clips, intervals = [], []
        for bag_index in range(self.bag_clips):
            left, right = width * bag_index, width * (bag_index + 1)
            seconds = min(self.clip_seconds, right - left)
            room = max(right - left - seconds, 0.0)
            start = left + (random_source.uniform(0, room) if self.training else room / 2)
            intervals.append((start, start + seconds))
            clips.append(decode_segment(record["video_path"], start, start + seconds, self.frames, self.size))
        result = {
            key: torch.stack([clip[key] for clip in clips])
            for key in ("video", "sampled_frame_times", "requested_frame_times", "repeated_frame_mask", "outside_interval_mask")
        }
        result.update({
            "sample_id": record["sample_id"], "path": record["video_path"],
            "clip_times": torch.tensor(intervals, dtype=torch.float64),
        })
        if "binary_label" in record:
            result["binary_label"] = torch.tensor(float(record["binary_label"]), dtype=torch.float32)
        return result
