"""Evaluation-only UBnormal frame references, with no spatial-label repair.

The publisher's ``scripts/write_frame_level_ground_truth.py`` assigns
``ground_truth[int(start):int(end + 1)] = 1`` from the original three-column
``*_tracks.txt`` file. Endpoints are zero based and inclusive. Normal videos
are all zero according to their official split-list designation. Object-ID
PNG maps are not binary anomaly maps and are not needed for this temporal
reference. Their geometry is deliberately neither read nor changed here.

Input preparation must not call the payload loader. A future test scorer must
first seal all fixed-model predictions and audit the locked identities. Merely
setting ``allow_test=True`` is not a substitute for those caller obligations.
Current real-data QA is restricted to the training and validation splits.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
from pathlib import Path
import re

import numpy as np


_INPUT_FIELDS = frozenset({"sample_id", "video_path", "frame_count", "width", "height", "source_split"})
_REFERENCE_FIELDS = frozenset({"sample_id", "video_name", "scene_id", "is_abnormal",
                               "annotation_directory", "tracks_path", "tracks_sha256"})
_VIDEO = re.compile(r"(normal|abnormal)_scene_([1-9][0-9]*)_scenario_?([0-9]+(?:_[0-9]+)?)(?:_(fog|fire|smoke))?", re.ASCII)
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
_SHA256 = re.compile(r"[a-f0-9]{64}", re.ASCII)


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive Python integer.")
    return value


@dataclass(frozen=True)
class TemporalTrack:
    object_id: int
    start_frame_index: int
    end_frame_index_inclusive: int


@dataclass(frozen=True)
class EvaluationReference:
    sample_id: str
    frame_indices: tuple[int, ...]
    frame_targets: np.ndarray
    native_width: int
    native_height: int
    tracks: tuple[TemporalTrack, ...]


def _exact_integer(token, maximum, name):
    """Accept integral decimal/scientific notation without binary-float rounding."""
    if not isinstance(token, str) or _NUMBER.fullmatch(token.strip()) is None:
        raise ValueError(f"{name} must use an ASCII decimal or scientific numeric token.")
    try:
        number = Decimal(token.strip())
    except InvalidOperation as error:
        raise ValueError(f"{name} is not a valid decimal token.") from error
    if not number.is_finite() or number != number.to_integral_value() or not 0 <= number <= maximum:
        raise ValueError(f"{name} must be a finite exact integer in its allowed range.")
    return int(number)


def parse_temporal_tracks(text, frame_count):
    """Strictly parse original publisher triples, preserving row order.

    Exact duplicate rows, fractional values, extra columns, comments, empty
    payloads, object ID zero, and out-of-range/reversed endpoints fail. Valid
    overlapping or unsorted intervals are retained and later unioned. No
    clipping, rounding, endpoint shift, inferred intervals, or fallback to
    masks/new_tracks files is performed. Object IDs are temporal provenance;
    their presence in pixel maps is outside this frame-only reader's scope.
    """
    count = _positive_integer(frame_count, "frame_count")
    if not isinstance(text, str):
        raise ValueError("Track payload must be decoded strict UTF-8 text.")
    result, seen = [], set()
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        tokens = line.split(",")
        if len(tokens) != 3:
            raise ValueError(f"Track line {line_number} requires exactly three comma-separated values.")
        object_id = _exact_integer(tokens[0], 2**63 - 1, "object_id")
        start = _exact_integer(tokens[1], count - 1, "start_frame_index")
        end = _exact_integer(tokens[2], count - 1, "end_frame_index_inclusive")
        if object_id == 0 or start > end:
            raise ValueError("Object IDs must be positive and inclusive start must not exceed end.")
        track = TemporalTrack(object_id, start, end)
        if track in seen:
            raise ValueError("Duplicate temporal track rows are not accepted.")
        seen.add(track)
        result.append(track)
    if not result:
        raise ValueError("Every officially abnormal video requires nonempty temporal tracks.")
    return tuple(result)


def frame_labels_from_tracks(frame_count, tracks):
    """Union validated zero-based inclusive intervals into immutable full-N labels."""
    count = _positive_integer(frame_count, "frame_count")
    if type(tracks) is not tuple or any(type(track) is not TemporalTrack for track in tracks):
        raise ValueError("Tracks must be a tuple of validated TemporalTrack records.")
    labels = np.zeros(count, dtype=np.uint8)
    seen = set()
    for track in tracks:
        if (type(track.object_id) is not int or not 0 < track.object_id <= 2**63 - 1
                or type(track.start_frame_index) is not int
                or type(track.end_frame_index_inclusive) is not int
                or not 0 <= track.start_frame_index <= track.end_frame_index_inclusive < count
                or track in seen):
            raise ValueError("Invalid, duplicate or out-of-range temporal track.")
        seen.add(track)
        labels[track.start_frame_index:track.end_frame_index_inclusive + 1] = 1
    return np.frombuffer(labels.tobytes(), dtype=np.uint8)


def validate_reference_mapping(input_records, reference_rows, *, allow_test=False):
    """Validate identities and paths using metadata only; never open payloads."""
    if type(allow_test) is not bool:
        raise ValueError("allow_test must be an explicit boolean.")
    for rows in (input_records, reference_rows):
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
            raise ValueError("Inputs and reference mappings must be nonempty sequences.")
    inputs, paths, names = {}, set(), set()
    for row in input_records:
        if not isinstance(row, Mapping) or set(row) != _INPUT_FIELDS:
            raise ValueError("Only sanitized native input fields are accepted.")
        sample = row["sample_id"]
        if (not isinstance(sample, str) or not sample or any(c.isspace() for c in sample)
                or sample in inputs or row["source_split"] not in ("train", "val", "test")):
            raise ValueError("Unique nonempty sample IDs and exact official splits are required.")
        if row["source_split"] == "test" and not allow_test:
            raise ValueError("Real-test reference loading is disabled by default.")
        if not isinstance(row["video_path"], str):
            raise ValueError("video_path must be an absolute string.")
        path = Path(row["video_path"])
        match = _VIDEO.fullmatch(path.stem)
        if not path.is_absolute() or not path.is_file() or path.suffix != ".mp4" or match is None:
            raise ValueError("Input video must be an existing absolute publisher-named .mp4.")
        if path.resolve() in paths or path.stem in names or path.parent.name != f"Scene{match[2]}":
            raise ValueError("Input aliases/repeated names and inconsistent scene paths are forbidden.")
        paths.add(path.resolve())
        names.add(path.stem)
        inputs[sample] = {**row, "video_path": path.resolve(), "video_name": path.stem,
                          "scene_id": int(match[2]), "is_abnormal": match[1] == "abnormal"}
        for key in ("frame_count", "width", "height"):
            _positive_integer(row[key], key)
    results, seen = [], set()
    for row in reference_rows:
        if not isinstance(row, Mapping) or set(row) != _REFERENCE_FIELDS:
            raise ValueError("Unexpected or missing temporal reference mapping fields.")
        sample = row["sample_id"]
        if not isinstance(sample, str) or sample not in inputs or sample in seen:
            raise ValueError("Reference mapping must uniquely cover the exact input IDs.")
        parent = inputs[sample]
        if (row["video_name"] != parent["video_name"] or type(row["scene_id"]) is not int
                or row["scene_id"] != parent["scene_id"] or type(row["is_abnormal"]) is not bool
                or row["is_abnormal"] != parent["is_abnormal"]):
            raise ValueError("Publisher video, scene and official normal/abnormal identities disagree.")
        directory = row["annotation_directory"]
        expected_directory = parent["video_path"].with_name(parent["video_name"] + "_annotations")
        if (not isinstance(directory, str) or not Path(directory).is_absolute()
                or Path(directory) != expected_directory or not Path(directory).is_dir()
                or Path(directory).is_symlink()):
            raise ValueError("Annotation directory must be the exact sibling publisher directory.")
        tracks = expected_directory / (parent["video_name"] + "_tracks.txt")
        if parent["is_abnormal"]:
            if (row["tracks_path"] != str(tracks) or not tracks.is_file() or tracks.is_symlink()
                    or not isinstance(row["tracks_sha256"], str)
                    or _SHA256.fullmatch(row["tracks_sha256"]) is None):
                raise ValueError("Abnormal temporal tracks require an exact existing path and SHA256.")
        elif row["tracks_path"] is not None or row["tracks_sha256"] is not None or tracks.exists():
            raise ValueError("Official normal membership requires no temporal track payload mapping.")
        seen.add(sample)
        results.append({**parent, "annotation_directory": expected_directory,
                        "tracks_path": tracks if parent["is_abnormal"] else None,
                        "tracks_sha256": row["tracks_sha256"]})
    if seen != set(inputs):
        raise ValueError("Reference mapping must cover every input parent exactly.")
    return sorted(results, key=lambda row: row["sample_id"])


def load_evaluation_references(input_records, reference_rows, *, allow_test=False):
    """Explicit payload access; caller must seal predictions before test use.

    Hash and parse every abnormal parent's original tracks before returning any
    labels. Normality is supplied by the pinned official split mapping, checked
    against its publisher basename. This reader cannot certify that the caller
    pinned the authentic split lists; the prospective execution lock must do so.
    """
    rows = validate_reference_mapping(input_records, reference_rows, allow_test=allow_test)
    parsed = {}
    for row in rows:
        if row["is_abnormal"]:
            try:
                payload = row["tracks_path"].read_bytes()
                if hashlib.sha256(payload).hexdigest() != row["tracks_sha256"]:
                    raise ValueError("Temporal track bytes no longer match the locked identity.")
                text = payload.decode("utf-8", errors="strict")
            except (OSError, UnicodeError) as error:
                raise ValueError("Cannot read strict UTF-8 original temporal tracks.") from error
            parsed[row["sample_id"]] = parse_temporal_tracks(text, row["frame_count"])
        else:
            parsed[row["sample_id"]] = ()
    return {row["sample_id"]: EvaluationReference(
        row["sample_id"], tuple(range(1, row["frame_count"] + 1)),
        frame_labels_from_tracks(row["frame_count"], parsed[row["sample_id"]]),
        row["width"], row["height"], parsed[row["sample_id"]]) for row in rows}
