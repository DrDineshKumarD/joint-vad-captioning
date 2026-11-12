"""Evaluation-only Ped1 literal temporal references, separately versioned.

Metadata validation opens neither the MATLAB source nor any mask pixels. Actual
reference values are opened only by the explicitly gated loader, after the
caller's cryptographic prediction seal and independent replay. The Boolean gate
documents ordering; it is not a security proof or substitute for those receipts.
There is one supported literal format and no runtime fallback label source.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import re

import numpy as np
from PIL import Image

from . import ped1_native
from .ped1_metrics import TEST_IDS, NATIVE_FRAMES, _native_records
from .ped2_references import EvaluationReference
from .ped2_reference_struct_adapter import parse_interval_annotations as _parse_literal_struct

MASK_PARENT_IDS = frozenset({"Test003", "Test004", "Test014", "Test018", "Test019",
    "Test021", "Test022", "Test023", "Test024", "Test032"})
REFERENCE_FIELDS = frozenset({"sample_id", "frame_count", "frame_indices", "temporal_annotation_path",
    "temporal_annotation_source_stat", "pixel_reference_paths", "pixel_reference_filename_coverage_available",
    "use", "reference_file_contents_read", "reference_pixel_values_decoded"})


def parse_interval_annotations(text, expected_frame_counts):
    """Accept only literal ordered TestVideoFile{end+1}.gt_frame appends.

    Inclusive positive integer singleton/range lists must be ordered, disjoint
    and bounded by200. The fixed ``end+1`` syntax is never evaluated.
    """
    if (not isinstance(expected_frame_counts, Mapping)
            or set(expected_frame_counts) != set(TEST_IDS)
            or any(type(value) is not int or value != NATIVE_FRAMES
                   for value in expected_frame_counts.values())):
        raise ValueError("Ped1 temporal references require all36 ordered200-position test clips.")
    return _parse_literal_struct(text, expected_frame_counts)


def validate_reference_mapping(input_records, reference_rows):
    """Check metadata and existing sanitized input loader; open no target values.

    The input loader rechecks the exact known bad raw TIFF identity and decode
    failure. This is input verification, not reference decoding. All36 temporal
    rows and exactly ten complete200-mask sequences are mandatory.
    """
    _native_records(input_records)
    dataset = ped1_native.Ped1ImputedFrameDataset(
        input_records, {"size": [224, 224]}, window_frames=16, stride_frames=8,
        missing_frame_policy=ped1_native.MISSING_FRAME_POLICY,
        declared_failure_sha256=ped1_native.KNOWN_FAILURE_SHA256)
    if (isinstance(reference_rows, (str, bytes)) or not isinstance(reference_rows, Sequence)
            or len(reference_rows) != len(TEST_IDS)):
        raise ValueError("Require complete36-parent Ped1 reference metadata.")
    all_input_paths = {path.resolve() for row in dataset.records for path in row["frame_paths"]}
    input_inodes = {(path.stat().st_dev, path.stat().st_ino) for path in all_input_paths}
    annotations, masks_seen, inode_seen, result = set(), set(), set(), []
    for row, identifier in zip(reference_rows, TEST_IDS, strict=True):
        if (not isinstance(row, Mapping) or set(row) != REFERENCE_FIELDS
                or row["sample_id"] != identifier or type(row["frame_count"]) is not int
                or row["frame_count"] != NATIVE_FRAMES
                or row["frame_indices"] != list(range(1, 201))
                or any(type(value) is not int for value in row["frame_indices"])
                or row["reference_file_contents_read"] is not False
                or row["reference_pixel_values_decoded"] is not False
                or not isinstance(row["use"], str)):
            raise ValueError("Reference metadata must retain all canonical native indices and unopened provenance.")
        value = row["temporal_annotation_path"]
        if not isinstance(value, str):
            raise ValueError("Temporal annotation path must be an absolute filename.")
        annotation = Path(value)
        if (not annotation.is_absolute() or annotation.name != "UCSDped1.m" or not annotation.is_file()
                or annotation.is_symlink() or annotation.parent.name != "Test"):
            raise ValueError("Require the one unaliased publisher UCSDped1.m annotation file.")
        if (not isinstance(row["temporal_annotation_source_stat"], Mapping)
                or dict(row["temporal_annotation_source_stat"]) != ped1_native.source_stat(annotation)):
            raise ValueError("Temporal annotation source stat differs from input-preparation metadata.")
        annotations.add(annotation.resolve())
        available = identifier in MASK_PARENT_IDS
        if type(row["pixel_reference_filename_coverage_available"]) is not bool or row["pixel_reference_filename_coverage_available"] != available:
            raise ValueError("Pixel mask coverage must match the fixed ten publisher sequences.")
        paths = row["pixel_reference_paths"]
        if (not isinstance(paths, list) or len(paths) != (200 if available else 0)
                or any(not isinstance(path, str) for path in paths)):
            raise ValueError("All200 masks are required where available; the other26 must have no invented masks.")
        mask_directory = annotation.parent / (identifier + "_gt")
        if available:
            if mask_directory.is_symlink() or not mask_directory.is_dir():
                raise ValueError("Available native mask directory must be an unaliased directory.")
            actual_names = {path.name for path in mask_directory.iterdir() if path.suffix.lower() == ".bmp"}
            if actual_names != {Path(path).name for path in paths}:
                raise ValueError("Complete native mask filename membership differs from the frozen mapping.")
        elif mask_directory.exists() or mask_directory.is_symlink():
            raise ValueError("Unexpected mask directory for one of the26 temporal-only parents.")
        parsed = []
        for index, value in enumerate(paths, 1):
            path = Path(value)
            numeric = re.fullmatch(r"([0-9]+)", path.stem)
            if (not path.is_absolute() or not path.is_file() or path.is_symlink()
                    or path.suffix.lower() != ".bmp" or numeric is None or int(numeric.group(1)) != index
                    or path.parent != annotation.parent / (identifier + "_gt")):
                raise ValueError("Mask filename order and native parent directory must align exactly with1..200.")
            resolved = path.resolve()
            inode = (path.stat().st_dev, path.stat().st_ino)
            if resolved in masks_seen or resolved in all_input_paths or inode in inode_seen or inode in input_inodes:
                raise ValueError("Reference masks cannot repeat or alias masks/input files.")
            masks_seen.add(resolved)
            inode_seen.add(inode)
            parsed.append(resolved)
        result.append({"sample_id": identifier, "frame_count": NATIVE_FRAMES,
            "frame_indices": tuple(range(1, 201)), "width": 238, "height": 158,
            "annotation_file": annotation.resolve(), "annotation_stat": dict(row["temporal_annotation_source_stat"]),
            "mask_paths": tuple(parsed), "pixel_reference_available": available})
    if len(annotations) != 1 or annotations & (all_input_paths | masks_seen):
        raise ValueError("All36 rows must share exactly one separate temporal reference file.")
    annotation = next(iter(annotations))
    if (annotation.stat().st_dev, annotation.stat().st_ino) in input_inodes | inode_seen:
        raise ValueError("Temporal annotation cannot alias any input or mask.")
    return result


def load_evaluation_references(input_records, reference_rows, *, predictions_sealed=False,
                               include_pixel_masks=False):
    """Open real target values only after the caller's seal/replay gate passes.

    Full200 native targets are retained even for excluded input position142.
    Every available mask sequence must agree exactly with temporal intervals.
    The other26 clips use parsed intervals, never fabricated all-zero masks.
    """
    if predictions_sealed is not True:
        raise ValueError("Reference values remain sealed until all predictions are frozen and independently replayed.")
    if type(include_pixel_masks) is not bool:
        raise ValueError("include_pixel_masks must be Boolean.")
    rows = validate_reference_mapping(input_records, reference_rows)
    annotation = rows[0]["annotation_file"]
    intervals = parse_interval_annotations(annotation.read_text(encoding="utf-8"),
        {row["sample_id"]: row["frame_count"] for row in rows})
    if ped1_native.source_stat(annotation) != rows[0]["annotation_stat"]:
        raise ValueError("Temporal annotation changed during reference loading.")
    positive_levels, results = set(), {}
    for row in rows:
        target = np.asarray(intervals[row["sample_id"]], dtype=np.bool_)
        pixel_targets, retained = [], []
        for index, path in enumerate(row["mask_paths"], 1):
            before = ped1_native.source_stat(path)
            try:
                with Image.open(path) as image:
                    if getattr(image, "n_frames", 1) != 1 or image.size != (row["width"], row["height"]):
                        raise ValueError("Masks must be single-page and exactly native238x158 geometry.")
                    if image.mode not in ("1", "L", "P"):
                        raise ValueError("Only binary single-channel native masks are supported.")
                    pixels = np.array(image, copy=True)
                if (pixels.ndim != 2 or pixels.shape != (158, 238)
                        or not np.isin(pixels, [0, 1, 255]).all()):
                    raise ValueError("Mask values must be binary0/1 or0/255 without thresholding.")
                positive_levels.update(int(value) for value in np.unique(pixels) if value != 0)
                if len(positive_levels) > 1:
                    raise ValueError("Positive mask encoding cannot mix1 and255 across native masks.")
                if ped1_native.source_stat(path) != before:
                    raise ValueError("Mask changed while loading.")
                mask = pixels != 0
                pixel_targets.append(bool(mask.any()))
                if include_pixel_masks:
                    retained.append(mask)
            except Exception as error:
                raise ValueError(f"Invalid mask for {row['sample_id']} native{index}: {error}") from error
        if row["pixel_reference_available"] and not np.array_equal(pixel_targets, target):
            raise ValueError(f"Pixel-mask and interval targets disagree for {row['sample_id']}; no fallback is allowed.")
        masks = np.stack(retained) if include_pixel_masks and row["pixel_reference_available"] else None
        target.setflags(write=False)
        if masks is not None:
            masks.setflags(write=False)
        results[row["sample_id"]] = EvaluationReference(row["sample_id"], row["frame_indices"], target,
            row["width"], row["height"], masks)
    return results
