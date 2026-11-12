"""Isolated future XD-Violence temporal references, exercised with fixtures only.

The publisher's ``list/make_gt.py`` at commit
f846d8cfc454943ec165bd2489b71e7dc0a1064d assigns ``targets[start:end] = 1``
in a native-length array: zero-based, end-exclusive. Its legacy scoring support
is the first ``16 * floor((N - 1) / 16)`` positions. Native prediction indices
remain 1..N; array position zero corresponds to native prediction index one.

Input preparation must never import/call this evaluation-only module. Only the
explicit load call opens annotation values, after every prediction is sealed.
The caller must separately verify the official800-parent membership, raw hashes,
native/legacy representation counts, and global prediction/reference lock.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


_INPUT_FIELDS = frozenset({"sample_id", "video_path", "frame_count", "width", "height", "source_split"})
_REFERENCE_FIELDS = frozenset({"sample_id", "video_filename", "binary_target"})
_INTEGER = re.compile(r"[0-9]+", re.ASCII)


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def canonical_video_name(value):
    """Normalize only one optional exact terminal .mp4; reject path/space keys."""
    if (not isinstance(value, str) or not value or any(char.isspace() for char in value)
            or any(char in value for char in ("/", "\\", "\x00")) or value in (".", "..")):
        raise ValueError("Video identity must be a nonempty whitespace-free basename.")
    name = value.removesuffix(".mp4")
    if not name or name.endswith(".mp4"):
        raise ValueError("Only one optional terminal .mp4 suffix may be normalized.")
    return name


def official_legacy_length(native_frame_count):
    """Return the publisher's support length, failing on empty legacy support."""
    count = _positive_integer(native_frame_count, "native_frame_count")
    length = 16 * ((count - 1) // 16)
    if length == 0:
        raise ValueError("The official legacy evaluation view has no frames.")
    return length


def validate_reference_mapping(input_records, reference_rows):
    """Check metadata only; do not read native pixels or temporal annotations.

    ``binary_target`` is the official parent weak label supplied by the pinned
    official test-list mapping, not a value inferred from missing intervals.
    """
    for rows in (input_records, reference_rows):
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
            raise ValueError("Inputs and reference mappings must be nonempty sequences.")
    inputs, input_paths = {}, set()
    for row in input_records:
        if not isinstance(row, Mapping) or set(row) != _INPUT_FIELDS:
            raise ValueError("Only sanitized native test input fields are accepted.")
        sample = row["sample_id"]
        if (not isinstance(sample, str) or not sample or any(char.isspace() for char in sample)
                or sample in inputs or row["source_split"] != "test"):
            raise ValueError("Unique nonempty test IDs and test source_split are required.")
        value = row["video_path"]
        if not isinstance(value, str):
            raise ValueError("video_path must be an absolute string.")
        path = Path(value)
        if not path.is_absolute() or not path.is_file() or path.suffix != ".mp4":
            raise ValueError("Input video paths must be existing absolute .mp4 files.")
        name = canonical_video_name(path.name)
        resolved = path.resolve()
        if resolved in input_paths:
            raise ValueError("Input paths and symlink aliases cannot repeat.")
        input_paths.add(resolved)
        inputs[sample] = {"sample_id": sample, "video_path": resolved,
                          "canonical_name": name,
                          **{key: _positive_integer(row[key], key)
                             for key in ("frame_count", "width", "height")}}
    results, seen, canonical_names = [], set(), set()
    for row in reference_rows:
        if not isinstance(row, Mapping) or set(row) != _REFERENCE_FIELDS:
            raise ValueError("Unexpected or missing official reference mapping fields.")
        sample = row["sample_id"]
        if not isinstance(sample, str) or sample not in inputs or sample in seen:
            raise ValueError("Reference IDs must uniquely cover the exact test inputs.")
        name = canonical_video_name(row["video_filename"])
        if name != inputs[sample]["canonical_name"] or name in canonical_names:
            raise ValueError("Official video names must uniquely match their input filenames.")
        target = row["binary_target"]
        if type(target) is not int or target not in (0, 1):
            raise ValueError("Official binary_target must be integer zero or one.")
        seen.add(sample)
        canonical_names.add(name)
        results.append({**inputs[sample], "binary_target": target})
    if seen != set(inputs):
        raise ValueError("Reference mapping must cover every input parent exactly.")
    return sorted(results, key=lambda row: row["sample_id"])


@dataclass(frozen=True)
class EvaluationReference:
    sample_id: str
    frame_indices: tuple[int, ...]
    frame_targets: np.ndarray
    native_width: int
    native_height: int
    # Original publisher integer endpoints and row order, before union.
    intervals: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class LegacyEvaluationView:
    sample_id: str
    frame_indices: tuple[int, ...]
    frame_targets: np.ndarray
    source_frame_count: int
    definition: str = "first_16_floor_N_minus_1_over_16_native_positions"


def load_evaluation_references(input_records, reference_rows, annotation_file):
    """Explicitly read strict event intervals and return complete native targets.

    Blank whitespace-only lines are ignored. Every other row is an exact
    canonical video name followed by a nonempty even count of ASCII base-ten
    integer endpoints. All positive parents require exactly one row. Normals
    must have no row. Valid overlapping/unsorted intervals are unioned in their
    original order; no interval sorting, clipping, shifting or label repair.
    """
    rows = validate_reference_mapping(input_records, reference_rows)
    path = Path(annotation_file)
    if not path.is_absolute() or not path.is_file() or path.resolve() in {row["video_path"] for row in rows}:
        raise ValueError("Annotation file must be an existing absolute file distinct from inputs.")
    expected = {row["canonical_name"]: row for row in rows}
    intervals_by_name = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeError) as error:
        raise ValueError("Cannot read strict UTF-8 XD temporal annotations.") from error
    for number, line in enumerate(lines, 1):
        fields = line.split()
        if not fields:
            continue
        name = canonical_video_name(fields[0])
        if name not in expected or name in intervals_by_name:
            raise ValueError(f"Unknown or duplicate temporal annotation identity on line {number}.")
        metadata = expected[name]
        if metadata["binary_target"] != 1:
            raise ValueError("A normal official test parent must not have a temporal event row.")
        tokens = fields[1:]
        if not tokens or len(tokens) % 2 or any(_INTEGER.fullmatch(token) is None for token in tokens):
            raise ValueError("Each positive row requires a nonempty even count of integer endpoints.")
        values = [int(token) for token in tokens]
        intervals = tuple(zip(values[::2], values[1::2], strict=True))
        if any(not 0 <= start < end <= metadata["frame_count"] for start, end in intervals):
            raise ValueError("Intervals must satisfy zero <= start < end <= native frame count.")
        intervals_by_name[name] = intervals
    positive_names = {row["canonical_name"] for row in rows if row["binary_target"] == 1}
    if set(intervals_by_name) != positive_names:
        raise ValueError("Every official positive parent requires exactly one temporal annotation row.")
    results = {}
    for row in rows:
        count = row["frame_count"]
        intervals = intervals_by_name.get(row["canonical_name"], ())
        targets = np.zeros(count, dtype=np.uint8)
        for start, end in intervals:
            targets[start:end] = 1
        # A bytes backing store makes targets immutable even via setflags.
        frozen = np.frombuffer(targets.tobytes(), dtype=np.uint8)
        results[row["sample_id"]] = EvaluationReference(row["sample_id"], tuple(range(1, count + 1)),
            frozen, row["width"], row["height"], intervals)
    return results


def legacy_evaluation_view(reference):
    """Select official temporal support without altering full native predictions.

    This supplies reference support only. It does not imitate the publisher's
    five-crop feature inference,16-frame score repetition, or24FPS extraction.
    """
    if not isinstance(reference, EvaluationReference):
        raise ValueError("An XD native EvaluationReference is required.")
    targets = reference.frame_targets
    if (not isinstance(targets, np.ndarray) or targets.ndim != 1 or targets.dtype != np.uint8
            or not np.isin(targets, (0, 1)).all()):
        raise ValueError("Native reference must be a one-dimensional binary uint8 vector.")
    count = len(targets)
    if (type(reference.frame_indices) is not tuple
            or any(type(index) is not int for index in reference.frame_indices)
            or reference.frame_indices != tuple(range(1, count + 1))):
        raise ValueError("Native prediction frame indices must equal one through N exactly.")
    length = official_legacy_length(count)
    frozen = np.frombuffer(targets[:length].tobytes(), dtype=np.uint8)
    return LegacyEvaluationView(reference.sample_id, reference.frame_indices[:length], frozen, count)
