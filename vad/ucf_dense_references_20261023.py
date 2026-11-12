"""Strict scorer-only native UCF temporal references, version20261023.

Publisher source is immutable. Its six fields contain no frame-count field.
The author's MATLAB evaluator uses1-based inclusive intervals and explicitly
intersects them with available support. We preserve all raw integers and make
that intersection an explicit policy; our N is decoded support, not a rounded
video duration. Structural audits allocate no frame-label arrays. The gated
loader is for a scorer after sealed predictions and independent replay; its
Boolean assertions document ordering but cannot authenticate those receipts.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import numpy as np

STRICT_POLICY = "strict_1based_inclusive"
AUTHOR_POLICY = "author_1based_inclusive_support_intersection"
POLICIES = frozenset({STRICT_POLICY, AUTHOR_POLICY})
CATEGORIES = frozenset({"Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion",
    "Fighting", "RoadAccidents", "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism", "Normal"})
SOURCE_SHA256 = "3b9542413f2ed9e94f73bf0488c151b3d7d595a8d2ad30f524e9243a2ae2a17c"


@dataclass(frozen=True)
class TemporalRecord:
    video_filename: str
    category: str
    raw_pairs: tuple[tuple[int, int], tuple[int, int]]
    source_line_number: int

    @property
    def intervals(self):
        return tuple(pair for pair in self.raw_pairs if pair != (-1, -1))


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive native integer.")
    return value


def _expected_filenames(expected):
    if (isinstance(expected, (str, bytes)) or not isinstance(expected, Sequence)
            or not expected or any(not isinstance(name, str) for name in expected)
            or len(set(expected)) != len(expected)):
        raise ValueError("Expected filenames must be a nonempty unique sequence.")
    return set(expected)


def _validate_record(record):
    if not isinstance(record, TemporalRecord):
        raise ValueError("Require a parsed immutable TemporalRecord.")
    _positive_integer(record.source_line_number, "source_line_number")
    if record.category not in CATEGORIES:
        raise ValueError("Unknown publisher category.")
    name = record.video_filename
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("Require a basename without a directory.")
    pattern = (r"Normal_Videos_[0-9]+_x264[.]mp4" if record.category == "Normal"
               else re.escape(record.category) + r"[0-9]+_x264[.]mp4")
    if re.fullmatch(pattern, name) is None:
        raise ValueError("Video basename must agree with its publisher category.")
    if (not isinstance(record.raw_pairs, tuple) or len(record.raw_pairs) != 2
            or any(not isinstance(pair, tuple) or len(pair) != 2
                   or any(type(v) is not int for v in pair) for pair in record.raw_pairs)):
        raise ValueError("Require exactly two literal integer endpoint pairs.")
    absent_seen = False
    for start, end in record.raw_pairs:
        if (start, end) == (-1, -1):
            absent_seen = True
            continue
        if start < 0 or end < 0:
            raise ValueError("Only paired -1 -1 absence sentinels are accepted.")
        if absent_seen:
            raise ValueError("An active event cannot follow an absent event.")
        if end < start:
            raise ValueError("Event endpoints cannot be reversed.")
    if (record.category == "Normal") != (len(record.intervals) == 0):
        raise ValueError("Normal rows must be absent; anomalous rows need an event.")
    return record


def parse_annotation_text(text, expected_video_filenames=None):
    """Parse only six-column publisher syntax, preserving raw integer pairs.

    Zero starts are retained for an explicit author-policy intersection, never
    interpreted as evidence of zero-based indexing. Overlapping/unordered event
    pairs are retained because the author writes their union, without sorting.
    """
    if not isinstance(text, str) or not text.strip() or "\x00" in text or "\ufeff" in text:
        raise ValueError("Require nonempty plain UTF-8 annotation text without BOM/NUL.")
    result = {}
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 6 or any(re.fullmatch(r"-?[0-9]+", v) is None for v in fields[2:]):
            raise ValueError(f"Line{line_number}: require six columns and four literal integers.")
        values = tuple(int(v) for v in fields[2:])
        row = _validate_record(TemporalRecord(fields[0], fields[1], (values[:2], values[2:]), line_number))
        if row.video_filename in result:
            raise ValueError("Duplicate video annotation row.")
        result[row.video_filename] = row
    if expected_video_filenames is not None and set(result) != _expected_filenames(expected_video_filenames):
        raise ValueError("Annotation membership differs from frozen input filenames.")
    return result


def project_intervals(record, frame_count, *, policy):
    """Return raw/effective provenance; never alter source endpoints silently."""
    _validate_record(record)
    _positive_integer(frame_count, "frame_count")
    if policy not in POLICIES:
        raise ValueError("Select one explicit native-index/support policy.")
    projected, adjustments = [], []
    for event_index, pair in enumerate(record.raw_pairs, 1):
        if pair == (-1, -1):
            continue
        start, end = pair
        if policy == STRICT_POLICY and (start < 1 or end > frame_count):
            raise ValueError("Raw interval lies outside strict1..N native support.")
        lo, hi = max(start, 1), min(end, frame_count)
        effective = [lo, hi] if lo <= hi else None
        projected.append(effective)
        if effective != [start, end]:
            adjustments.append({"video_filename": record.video_filename,
                "source_line_number": record.source_line_number, "event_index": event_index,
                "decoded_frames": frame_count, "raw": [start, end], "effective": effective,
                "reason": "explicit_author_policy_intersection_with_decoded_1_to_N"})
    return {"video_filename": record.video_filename, "decoded_frames": frame_count,
        "policy": policy, "raw_pairs": [list(pair) for pair in record.raw_pairs],
        "effective_intervals": projected, "support_adjustments": adjustments}


def audit_reference_structure(records, frame_counts, *, policy):
    """Count syntax/support properties without allocating target arrays."""
    if (not isinstance(records, Mapping) or not isinstance(frame_counts, Mapping)
            or not records or set(records) != set(frame_counts)):
        raise ValueError("Complete annotation and native-count mappings must agree.")
    adjusted, normal, anomalous, events, zero_starts = [], 0, 0, 0, 0
    total_frames = 0
    for name, row in records.items():
        if name != row.video_filename:
            raise ValueError("Reference mapping key must match parsed filename.")
        projection = project_intervals(row, frame_counts[name], policy=policy)
        total_frames += frame_counts[name]
        normal += int(row.category == "Normal")
        anomalous += int(row.category != "Normal")
        events += len(row.intervals)
        zero_starts += sum(start == 0 for start, _ in row.intervals)
        adjusted.extend(projection["support_adjustments"])
    return {"records": len(records), "normal_records": normal, "anomalous_records": anomalous,
        "active_intervals": events, "absent_pairs": 2 * len(records) - events,
        "zero_start_intervals": zero_starts, "decoded_frames": total_frames, "policy": policy,
        "support_adjustments": adjusted, "label_arrays_constructed": False,
        "anomaly_metrics_computed": False}


def _input_mapping(input_records):
    if isinstance(input_records, (str, bytes)) or not isinstance(input_records, Sequence) or not input_records:
        raise ValueError("Require frozen sanitized input rows.")
    by_name, ids = {}, set()
    for row in input_records:
        if (not isinstance(row, Mapping) or not isinstance(row.get("sample_id"), str)
                or not row["sample_id"] or not isinstance(row.get("video_path"), str)):
            raise ValueError("Input metadata requires opaque sample ID and media path.")
        name = Path(row["video_path"]).name
        _positive_integer(row.get("decoded_frames"), "decoded_frames")
        if name in by_name or row["sample_id"] in ids:
            raise ValueError("Input sample IDs and video basenames cannot repeat.")
        by_name[name] = row
        ids.add(row["sample_id"])
    return by_name


def load_frame_references(source_path, input_records, *, expected_sha256, policy,
                          expected_support_adjustments, predictions_sealed=False,
                          independent_replay_passed=False):
    """Scorer-only labels after both caller gates and exact source/bounds checks.

    Full native timelines are retained. The exact membership is controlled
    by the frozen input rows, never inferred from observed performance. Callers
    must further authenticate their prediction registry and replay receipts.
    """
    if predictions_sealed is not True or independent_replay_passed is not True:
        raise ValueError("Actual labels require sealed predictions and independent replay.")
    if (not isinstance(expected_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None):
        raise ValueError("Require explicit SHA256 identity.")
    if not isinstance(expected_support_adjustments, list):
        raise ValueError("Require the predeclared exact support-adjustment list.")
    by_name = _input_mapping(input_records)
    path = Path(source_path)
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise ValueError("Source must be an absolute unaliased reference file.")
    before = path.stat()
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Annotation byte identity differs.")
    records = parse_annotation_text(payload.decode("utf-8", errors="strict"), list(by_name))
    audit = audit_reference_structure(records, {name: row["decoded_frames"] for name, row in by_name.items()}, policy=policy)
    if audit["support_adjustments"] != expected_support_adjustments:
        raise ValueError("Actual support adjustments differ from predeclared exact list.")
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("Annotation changed during loading.")
    labels = {}
    for name, row in by_name.items():
        count = row["decoded_frames"]
        target = np.zeros(count, dtype=np.uint8)
        projection = project_intervals(records[name], count, policy=policy)
        for pair in projection["effective_intervals"]:
            if pair is not None:
                start, end = pair
                target[start - 1:end] = 1
        target.setflags(write=False)
        labels[row["sample_id"]] = target
    return labels, audit
