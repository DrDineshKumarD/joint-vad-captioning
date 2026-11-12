"""Pinned, explicit-label RTFM inputs for custom train/validation development.

This adapter reads no anomaly intervals or test reference arrays. The pinned
parent mapping provides identity and split membership; list position never
provides a label. Native RGB/tail-padded features are an adaptation, not the
published JPEG feature archive. Pilot admission needs explicit opt-in both at
manifest admission and when constructing the training bag dataset.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset


SCHEMA = "rtfm_development_features_v1"
SUPPORT_POLICY = "native_stride16_repeat_last_tail_v1"
LABEL_ROLE = "explicit_video_level_development_label"
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_SUPPORT_KEYS = {
    "native_support_start0", "native_support_stop0", "input_ordinals0",
    "padding_mask", "frame_pts", "frame_time_base_num", "frame_time_base_den",
    "frame_rgb_sha256", "crop_input_sha256",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pin(ref):
    if not isinstance(ref, dict) or not isinstance(ref.get("path"), str):
        raise ValueError("Artifact needs an absolute path and SHA256")
    path = Path(ref["path"])
    expected = ref.get("sha256")
    if not path.is_absolute() or not isinstance(expected, str) or not _HEX.fullmatch(expected):
        raise ValueError("Artifact needs an absolute path and SHA256")
    if sha256(path) != expected:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return path


def _json(ref):
    path = _pin(ref)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError(f"Artifact changed during read: {path}")
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _features(path, expected_sha256, expected_shape):
    _pin({"path": str(path), "sha256": expected_sha256})
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.memmap) or array.dtype != np.dtype(np.float32):
        raise ValueError("Features must be a memory-mappable FP32 NPY array")
    if array.shape != tuple(expected_shape) or array.ndim != 3 or array.shape[1:] != (10, 2048):
        raise ValueError("Features must have shape [T,10,2048]")
    if array.shape[0] < 1:
        raise ValueError("Features need at least one snippet")
    for start in range(0, len(array), 256):
        if not np.isfinite(array[start:start + 256]).all():
            raise ValueError("Features contain non-finite values")
    return array


def _support(ref, record, audit):
    n = _positive_int(record.get("native_frame_count"), "native_frame_count")
    t = (n + 15) // 16
    with np.load(_pin(ref), allow_pickle=False) as archive:
        if set(archive.files) != _SUPPORT_KEYS:
            raise ValueError("Support array fields must contain only the declared native support")
        arrays = {key: archive[key] for key in archive.files}
    shapes = {
        "native_support_start0": (t,), "native_support_stop0": (t,),
        "input_ordinals0": (t, 16), "padding_mask": (t, 16),
        "frame_pts": (n,), "frame_time_base_num": (n,), "frame_time_base_den": (n,),
        "frame_rgb_sha256": (n,), "crop_input_sha256": (t,),
    }
    for key, value in arrays.items():
        expected_dtype = np.dtype("S64") if key.endswith("sha256") else np.dtype(bool) if key == "padding_mask" else np.dtype(np.int64)
        if value.shape != shapes[key] or value.dtype != expected_dtype:
            raise ValueError(f"Invalid support shape or dtype: {key}")
    starts = np.arange(t, dtype=np.int64) * 16
    positions = starts[:, None] + np.arange(16, dtype=np.int64)[None, :]
    expected = {
        "native_support_start0": starts,
        "native_support_stop0": np.minimum(starts + 16, n),
        "input_ordinals0": np.minimum(positions, n - 1),
        "padding_mask": positions >= n,
    }
    if any(not np.array_equal(arrays[key], value) for key, value in expected.items()):
        raise ValueError("Support is not complete stride16 with final-frame tail padding")
    for key in ("frame_rgb_sha256", "crop_input_sha256"):
        if any(not _HEX.fullmatch(value.decode("ascii", errors="replace")) for value in arrays[key]):
            raise ValueError(f"Invalid support digest: {key}")
    pts, nums, dens = (arrays[key] for key in ("frame_pts", "frame_time_base_num", "frame_time_base_den"))
    if np.any(nums <= 0) or np.any(dens <= 0):
        raise ValueError("Native time bases must be positive")
    for i in range(1, n):
        if int(pts[i]) * int(nums[i]) * int(dens[i - 1]) <= int(pts[i - 1]) * int(nums[i - 1]) * int(dens[i]):
            raise ValueError("Native timestamps must increase strictly")
    with np.load(_pin(audit["timeline_npz"]), allow_pickle=False) as timeline:
        pairs = (("frame_pts", "pts"), ("frame_time_base_num", "time_base_num"), ("frame_time_base_den", "time_base_den"))
        if not np.array_equal(timeline["ordinal0"], np.arange(n, dtype=np.int64)):
            raise ValueError("Native audit ordinals disagree with support")
        if any(not np.array_equal(arrays[key], timeline[source]) for key, source in pairs):
            raise ValueError("Native audit clock disagrees with support")
        rgb = timeline["rgb_sha256"]
        if rgb.shape != (n, 32) or rgb.dtype != np.uint8:
            raise ValueError("Invalid native audit RGB hashes")
        if not np.array_equal(arrays["frame_rgb_sha256"], np.array([row.tobytes().hex().encode("ascii") for row in rgb], dtype="S64")):
            raise ValueError("Native audit RGB identity disagrees with support")
    return n, t


@dataclass(frozen=True)
class FeatureEntry:
    video_id: str
    split: str
    binary_label: int
    content_group: str
    feature_path: Path
    feature_sha256: str
    feature_shape: tuple
    native_frame_count: int


@dataclass(frozen=True)
class DevelopmentManifest:
    path: Path
    sha256: str
    entries: tuple
    full_development_complete: bool


def load_development_manifest(path, expected_sha256, *, allow_pilot_subset=False):
    """Admit actual feature/support bytes; reject test and incomplete coverage.

    The expected manifest hash must come from the caller's frozen protocol.
    Complete coverage is determined by every train/val parent in its pinned
    mapping, rather than a hard-coded position or class-count boundary.
    """
    path = Path(path)
    manifest = _json({"path": str(path), "sha256": expected_sha256})
    if manifest.get("schema_version") != SCHEMA or manifest.get("purpose") != "train_validation_only":
        raise ValueError("Not a train/validation development feature manifest")
    complete = manifest.get("full_development_complete")
    scope = manifest.get("coverage_scope")
    if complete is True and scope == "full_development":
        pass
    elif complete is False and scope == "pilot_subset" and allow_pilot_subset is True:
        pass
    else:
        raise ValueError("Incomplete development manifest; pilot QA needs explicit opt-in")
    mapping = _json(manifest["parent_mapping"])
    parents = mapping.get("parents")
    if not isinstance(parents, list) or not parents:
        raise ValueError("Parent mapping is empty")
    by_id = {}
    test_groups = set()
    expected_ids = set()
    for parent in parents:
        video_id = parent["video_id"]
        if not isinstance(video_id, str) or not video_id or video_id in by_id:
            raise ValueError("Parent mapping IDs must be unique nonempty strings")
        by_id[video_id] = parent
        if parent["split"] in ("train", "val"):
            expected_ids.add(video_id)
        elif parent["split"] == "test":
            test_groups.add(parent["content_group"])
        else:
            raise ValueError("Unknown parent mapping split")
    rows = manifest.get("entries")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Feature manifest is empty")
    seen_ids, seen_groups, admitted = set(), set(), []
    for row in rows:
        video_id = row.get("video_id")
        parent = by_id.get(video_id)
        if parent is None or row.get("split") not in ("train", "val") or parent["split"] not in ("train", "val"):
            raise ValueError("Only mapped train/validation entries may be admitted")
        if parent.get("binary_label_role") != LABEL_ROLE:
            raise ValueError("Scorer-only labels cannot enter development")
        if type(row.get("binary_label")) is not int or row["binary_label"] not in (0, 1):
            raise ValueError("A binary development label must be explicit")
        for key in ("split", "binary_label", "content_group"):
            if row.get(key) != parent.get(key):
                raise ValueError(f"Parent mapping identity disagreement: {key}")
        group = row["content_group"]
        if not isinstance(group, str) or not group or group in test_groups:
            raise ValueError("Invalid or test-overlapping development content group")
        if video_id in seen_ids or group in seen_groups:
            raise ValueError("Duplicate development parent or content group")
        seen_ids.add(video_id)
        seen_groups.add(group)
        record = _json(row["record"])
        if any(record.get(key) != row[key] for key in ("video_id", "split", "binary_label", "content_group")):
            raise ValueError("Feature record identity disagreement")
        if record.get("full_video_feature_file") is not True or record.get("support_policy") != SUPPORT_POLICY:
            raise ValueError("A complete native-tail feature record is required")
        for key in ("feature", "support"):
            if record.get(key + "_path") != row[key].get("path") or record.get(key + "_sha256") != row[key].get("sha256"):
                raise ValueError(f"Feature record does not bind {key} bytes")
        raw_hash = record.get("raw_sha256")
        if not isinstance(raw_hash, str) or not _HEX.fullmatch(raw_hash):
            raise ValueError("Raw video hash provenance is missing")
        audit = _json(record["native_audit"])
        if audit.get("passed") is not True or audit.get("video_id") != video_id or audit.get("split") != row["split"]:
            raise ValueError("Native input audit failed or identity disagrees")
        if audit.get("video_path") != parent.get("video_path") or any(audit.get(key, {}).get("sha256") != raw_hash for key in ("raw_before", "raw_after")):
            raise ValueError("Native audit does not bind unchanged source video")
        if audit.get("frames") != record.get("native_frame_count"):
            raise ValueError("Native frame count provenance disagreement")
        n, t = _support(row["support"], record, audit)
        shape = (t, 10, 2048)
        if record.get("feature_shape") != list(shape) or record.get("feature_dtype") != "float32":
            raise ValueError("Feature record shape/dtype disagreement")
        feature_path = Path(row["feature"]["path"])
        _features(feature_path, row["feature"]["sha256"], shape)
        admitted.append(FeatureEntry(video_id, row["split"], row["binary_label"], group,
            feature_path, row["feature"]["sha256"], shape, n))
    if complete is True and seen_ids != expected_ids:
        raise ValueError("Complete manifest must cover every mapped train and validation parent")
    return DevelopmentManifest(path, expected_sha256, tuple(admitted), complete)


def mean_pool_32(features):
    """Author RTFM positive-index linspace/mean/repeat pooling, crop by crop."""
    if features.ndim != 3 or features.shape[0] < 1 or features.shape[1:] != (10, 2048) or features.dtype != np.float32:
        raise ValueError("Pooling expects nonempty FP32 [T,10,2048]")
    boundaries = np.linspace(0, len(features), 33).astype(np.int64)
    output = np.zeros((10, 32, 2048), dtype=np.float32)
    for crop in range(10):
        values = features[:, crop, :]
        for index in range(32):
            start, stop = boundaries[index:index + 2]
            output[crop, index, :] = np.mean(values[start:stop, :], axis=0) if start != stop else values[start, :]
    return output


class RTFMTrainingDataset(Dataset):
    """Separate normal/anomalous bags; returns the author's optimizer interface."""

    def __init__(self, manifest, *, is_normal, allow_pilot_subset=False):
        if not isinstance(manifest, DevelopmentManifest) or type(is_normal) is not bool:
            raise ValueError("An admitted development manifest and explicit is_normal are required")
        if not manifest.full_development_complete and allow_pilot_subset is not True:
            raise ValueError("Training rejects partial coverage; pilot QA needs explicit opt-in")
        self.entries = tuple(entry for entry in manifest.entries if entry.split == "train" and entry.binary_label == int(not is_normal))
        if not self.entries:
            raise ValueError("No training parents for the requested explicit label")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        entry = self.entries[index]
        values = _features(entry.feature_path, entry.feature_sha256, entry.feature_shape)
        return torch.from_numpy(mean_pool_32(values)), torch.tensor(float(entry.binary_label), dtype=torch.float32)


class ValidationFeatureReader:
    """Unpooled read-only validation features for full-context crop-serial inference."""

    def __init__(self, manifest):
        if not isinstance(manifest, DevelopmentManifest):
            raise ValueError("An admitted development manifest is required")
        self.entries = tuple(entry for entry in manifest.entries if entry.split == "val")
        self._by_id = {entry.video_id: entry for entry in self.entries}

    def read(self, video_id):
        if video_id not in self._by_id:
            raise ValueError("Only validation parent IDs may be read")
        entry = self._by_id[video_id]
        return _features(entry.feature_path, entry.feature_sha256, entry.feature_shape)
