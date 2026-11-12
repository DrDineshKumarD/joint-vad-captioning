"""Explicit, evaluation-only Ped2 targets; never import from input loaders.

Metadata validation does not open images or annotation text. Only
``load_evaluation_references`` opens reference values, and callers must invoke it
after their scoring protocol and predictions are frozen. It never resizes or
crops masks: native binary masks are used only to derive frame targets. The
planned mask encodings are 0/1 or 0/255 (zero normal, nonzero anomalous), with
one positive encoding throughout a scoring call. Unsupported or mixed encodings
fail rather than being silently thresholded. These are explicit format
assumptions, not encodings specified by the local publisher README.

The MATLAB reader is a parser, not an interpreter. It accepts only inclusive
one-based integer ranges in an explicitly enumerated ``gt_frame`` cell array.
No MATLAB, shell, or Python code from annotation files is executed.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image


_ID = re.compile(r"Test([0-9]{3})")
_INPUT_FIELDS = frozenset({"sample_id", "frame_paths", "frame_indices", "frame_count", "width", "height", "source_split"})
_REFERENCE_FIELDS = frozenset({"sample_id", "mask_paths", "frame_indices", "annotation_file", "use"})


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _counts(counts: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(counts, Mapping) or not counts:
        raise ValueError("Expected nonempty sample-to-frame-count metadata.")
    if any(not isinstance(key, str) or _ID.fullmatch(key) is None for key in counts):
        raise ValueError("Ped2 test IDs must have the form Test001.")
    expected = {f"Test{number:03d}" for number in range(1, len(counts) + 1)}
    if set(counts) != expected:
        raise ValueError("Test sample IDs must be unique and contiguous from Test001.")
    return {key: _positive_int(counts[key], "frame_count") for key in sorted(counts)}


def _indices(values: Any, count: int) -> None:
    if not isinstance(values, list) or any(type(value) is not int for value in values) or values != list(range(1, count + 1)):
        raise ValueError("frame_indices must equal the integer list 1..frame_count.")


def _paths(values: Any, count: int, suffixes: set[str], directory_name: str) -> tuple[Path, ...]:
    if not isinstance(values, list) or len(values) != count or not all(isinstance(value, str) for value in values):
        raise ValueError("Paths must be a frame_count-length list of absolute strings.")
    paths = tuple(Path(value) for value in values)
    for index, path in enumerate(paths, 1):
        if not path.is_absolute() or not path.is_file() or path.suffix.lower() not in suffixes:
            raise ValueError("Every reference/input path must be an existing absolute file of the expected type.")
        name_index = re.fullmatch(r"(?:frame)?([0-9]+)", path.stem, flags=re.IGNORECASE)
        if name_index is None or int(name_index.group(1)) != index:
            raise ValueError("Numeric filenames must align exactly with frame indices 1..N.")
    if len({path.parent for path in paths}) != 1 or paths[0].parent.name != directory_name:
        raise ValueError("Sequence paths must belong to their declared sample directory.")
    resolved = tuple(path.resolve() for path in paths)
    if len(set(resolved)) != count:
        raise ValueError("Paths or symbolic-link aliases cannot repeat within a sequence.")
    return resolved


def validate_reference_mapping(
    input_records: Sequence[Mapping[str, Any]], reference_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Check full test membership, paths, numeric alignment and native metadata.

    Only filenames and file existence are inspected. No image is decoded and no
    annotation text is read. Returned dictionaries are for this reader alone;
    never pass these reference-bearing records to an input dataset.
    """
    for rows in (input_records, reference_rows):
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
            raise ValueError("Inputs and references must be nonempty sequences of mappings.")
    inputs: dict[str, dict[str, Any]] = {}
    all_inputs: set[Path] = set()
    for row in input_records:
        if not isinstance(row, Mapping) or set(row) != _INPUT_FIELDS:
            raise ValueError("Only sanitized test input fields are accepted.")
        sample = row["sample_id"]
        if not isinstance(sample, str) or _ID.fullmatch(sample) is None or sample in inputs or row["source_split"] != "test":
            raise ValueError("Test input sample IDs must be unique and explicitly test-only.")
        count = _positive_int(row["frame_count"], "frame_count")
        width, height = (_positive_int(row[key], key) for key in ("width", "height"))
        _indices(row["frame_indices"], count)
        paths = _paths(row["frame_paths"], count, {".tif", ".tiff"}, sample)
        if all_inputs.intersection(paths):
            raise ValueError("Input paths cannot repeat across samples.")
        all_inputs.update(paths)
        inputs[sample] = {"frame_count": count, "width": width, "height": height}
    _counts({key: value["frame_count"] for key, value in inputs.items()})
    result, seen, all_masks, annotations = [], set(), set(), set()
    for row in reference_rows:
        if not isinstance(row, Mapping) or not {"sample_id", "frame_indices", "mask_paths", "annotation_file"}.issubset(row) or set(row) - _REFERENCE_FIELDS:
            raise ValueError("Unexpected or missing reference mapping fields.")
        sample = row["sample_id"]
        if not isinstance(sample, str) or sample not in inputs or sample in seen:
            raise ValueError("Reference IDs must uniquely match the complete test input split.")
        seen.add(sample)
        metadata = inputs[sample]
        _indices(row["frame_indices"], metadata["frame_count"])
        paths = _paths(row["mask_paths"], metadata["frame_count"], {".bmp"}, sample + "_gt")
        if all_masks.intersection(paths) or all_inputs.intersection(paths):
            raise ValueError("Mask paths cannot repeat or alias input frames.")
        all_masks.update(paths)
        annotation_value = row["annotation_file"]
        if not isinstance(annotation_value, str):
            raise ValueError("annotation_file must be an absolute MATLAB file path.")
        annotation = Path(annotation_value)
        if not annotation.is_absolute() or not annotation.is_file() or annotation.suffix.lower() != ".m":
            raise ValueError("annotation_file must name an existing absolute .m file.")
        annotation = annotation.resolve()
        annotations.add(annotation)
        if "use" in row and not isinstance(row["use"], str):
            raise ValueError("Reference use metadata must be a string.")
        result.append({"sample_id": sample, **metadata, "frame_indices": tuple(row["frame_indices"]),
                       "mask_paths": paths, "annotation_file": annotation})
    if seen != set(inputs) or len(annotations) != 1 or annotations.intersection(all_inputs | all_masks):
        raise ValueError("References must cover every test input and share one separate annotation file.")
    return sorted(result, key=lambda row: row["sample_id"])


def _range_targets(expression: str, count: int) -> np.ndarray:
    if not expression.startswith("[") or not expression.endswith("]"):
        raise ValueError("Every gt_frame entry must be an explicit bracketed integer-range list.")
    body = expression[1:-1].strip()
    labels = np.zeros(count, dtype=np.bool_)
    if not body:
        return labels
    tokens = re.split(r"[\s,;]+", re.sub(r"\s*:\s*", ":", body))
    if any(not token for token in tokens):
        raise ValueError("Empty interval elements are unsupported.")
    previous_end = 0
    for token in tokens:
        match = re.fullmatch(r"([1-9][0-9]*)(?::([1-9][0-9]*))?", token)
        if match is None:
            raise ValueError("Only positive singleton indices and inclusive start:end ranges are supported.")
        start, end = int(match.group(1)), int(match.group(2) or match.group(1))
        if start <= previous_end or end < start or end > count:
            raise ValueError("Intervals must be ordered, disjoint, inclusive and within native frame bounds.")
        labels[start - 1:end] = True
        previous_end = end
    return labels


def parse_interval_annotations(text: str, expected_frame_counts: Mapping[str, int]) -> dict[str, np.ndarray]:
    """Parse a restricted gt_frame cell-array syntax without executing code.

    Supported forms are ``gt_frame = cell(N,1); gt_frame{1} = [2:4];``
    (all entries explicitly assigned) or ``gt_frame = { [2:4]; [1:3] };``.
    A ``function [gt_frame] = UCSDped2`` header, comments, and trailing ``end``
    are optional. No arithmetic, variables, steps, calls or implicit entries.
    """
    counts = _counts(expected_frame_counts)
    if not isinstance(text, str) or "\x00" in text:
        raise ValueError("Annotation text must be a string without NUL characters.")
    source = "\n".join(line.split("%", 1)[0] for line in text.splitlines()).strip()
    header = re.match(r"function\s+(?:\[\s*gt_frame\s*\]|gt_frame)\s*=\s*UCSDped2(?:\s*\(\s*\))?\s*(?:\n|;)", source)
    if header:
        source = source[header.end():].strip()
    source = re.sub(r"(?:^|\s)end\s*;?\s*$", "", source).strip()
    entries: dict[int, str] = {}
    literal = re.fullmatch(r"gt_frame\s*=\s*\{(.*)\}\s*;?", source, flags=re.DOTALL)
    if literal:
        body = literal.group(1).strip()
        position = 0
        for match in re.finditer(r"\[[^\[\]]*\]\s*(?:[,;]|$)", body):
            if body[position:match.start()].strip():
                raise ValueError("Unsupported gt_frame cell-array syntax.")
            entries[len(entries) + 1] = re.match(r"\[[^\[\]]*\]", match.group()).group()
            position = match.end()
        if body[position:].strip():
            raise ValueError("Unsupported gt_frame cell-array syntax.")
    else:
        allocation = re.match(r"gt_frame\s*=\s*cell\(\s*([1-9][0-9]*)\s*,\s*([1-9][0-9]*)\s*\)\s*;", source)
        if allocation:
            dimensions = (int(allocation.group(1)), int(allocation.group(2)))
            if dimensions not in ((len(counts), 1), (1, len(counts))):
                raise ValueError("gt_frame allocation disagrees with test clip count.")
            source = source[allocation.end():].strip()
        position = 0
        for match in re.finditer(r"gt_frame\s*\{\s*([1-9][0-9]*)\s*\}\s*=\s*(\[[^\[\]]*\])\s*;", source):
            if source[position:match.start()].strip():
                raise ValueError("Unsupported MATLAB annotation syntax; nothing was executed.")
            index = int(match.group(1))
            if index in entries:
                raise ValueError("Duplicate gt_frame assignment.")
            entries[index] = match.group(2)
            position = match.end()
        if source[position:].strip():
            raise ValueError("Unsupported MATLAB annotation syntax; nothing was executed.")
    if set(entries) != set(range(1, len(counts) + 1)):
        raise ValueError("Annotation entries must cover the exact complete test split.")
    return {sample: _range_targets(entries[index], counts[sample]) for index, sample in enumerate(counts, 1)}


@dataclass(frozen=True)
class EvaluationReference:
    sample_id: str
    frame_indices: tuple[int, ...]
    frame_targets: np.ndarray
    native_width: int
    native_height: int
    pixel_masks: np.ndarray | None


def load_evaluation_references(
    input_records: Sequence[Mapping[str, Any]], reference_rows: Sequence[Mapping[str, Any]],
    *, include_pixel_masks: bool = False,
) -> dict[str, EvaluationReference]:
    """Explicitly unseal target values for future scoring, after predictions lock.

    Every decoded mask must be single-page, single-channel, native-size and
    contain only 0/1 or 0/255 (Boolean mode is 0/1). For palette BMPs, the
    original palette index is the binary target, without color conversion.
    One positive level must be used consistently throughout the scoring call.
    Any nonzero native pixel marks that frame anomalous.
    These frame targets must exactly equal the separately parsed intervals;
    discrepancies stop evaluation instead of choosing a preferred label source.
    No real references are opened by importing this module or validating metadata.
    """
    if type(include_pixel_masks) is not bool:
        raise ValueError("include_pixel_masks must be Boolean.")
    rows = validate_reference_mapping(input_records, reference_rows)
    intervals = parse_interval_annotations(rows[0]["annotation_file"].read_text(encoding="utf-8"),
                                           {row["sample_id"]: row["frame_count"] for row in rows})
    results, positive_levels = {}, set()
    for row in rows:
        targets, retained = [], []
        for index, path in enumerate(row["mask_paths"], 1):
            try:
                with Image.open(path) as image:
                    if getattr(image, "n_frames", 1) != 1 or image.size != (row["width"], row["height"]):
                        raise ValueError("Masks must be single-page and match native input geometry.")
                    if image.mode not in ("1", "L", "P"):
                        raise ValueError("Only single-channel binary mask images are supported.")
                    pixels = np.array(image, copy=True)
                    if pixels.ndim != 2 or not np.isin(pixels, [0, 1, 255]).all():
                        raise ValueError("Mask values must be binary 0/1 or 0/255; implicit thresholding is forbidden.")
                    positive_levels.update(int(value) for value in np.unique(pixels) if value != 0)
                    if len(positive_levels) > 1:
                        raise ValueError("Positive mask encoding cannot mix 1 and 255 within or across samples.")
                mask = pixels != 0
                targets.append(bool(mask.any()))
                if include_pixel_masks:
                    retained.append(mask)
            except Exception as error:
                raise ValueError(f"Invalid mask for {row['sample_id']} frame {index}: {error}") from error
        target_array = np.asarray(targets, dtype=np.bool_)
        if not np.array_equal(target_array, intervals[row["sample_id"]]):
            raise ValueError(f"Pixel-mask and interval frame targets disagree for {row['sample_id']}; evaluation stopped.")
        masks = np.stack(retained) if include_pixel_masks else None
        target_array.setflags(write=False)
        if masks is not None:
            masks.setflags(write=False)
        results[row["sample_id"]] = EvaluationReference(row["sample_id"], row["frame_indices"], target_array,
                                                        row["width"], row["height"], masks)
    return results
