"""Evaluation-only literal metadata adapter; original pinned reader is unchanged.

This extends only harmless MATLAB file structure, fixed before real target reads.
No expression, function call, interpolation, path operation, or MATLAB execution
is supported. Mask semantics are identical to the original locked reader.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from PIL import Image

from .ped2_references import (
    EvaluationReference, _counts, parse_interval_annotations as parse_gt,
    validate_reference_mapping,
)


def normalize_literal_metadata(text, expected_frame_counts):
    """Remove a strict header and optional explicit TestVideoFile name literals.

    Accepted metadata is TestVideoFile{n}='TestNNN'; for every declared clip,
    optionally preceded by TestVideoFile=cell(N,1) or cell(1,N). A literal
    TestVideoFile={'Test001';'Test002';...}; cell array is also supported.
    A multi-output function header may name exactly gt_frame and TestVideoFile
    in either order. Every metadata name must equal its canonical numbered ID.
    """
    counts = _counts(expected_frame_counts)
    if not isinstance(text, str) or '\x00' in text:
        raise ValueError('Annotation text must be a string without NUL characters.')
    source = '\n'.join(line.split('%', 1)[0] for line in text.splitlines()).strip()
    header = re.match(r'function\s+(\[[^\[\]\n]*\]|gt_frame)\s*=\s*UCSDped2(?:\s*\(\s*\))?\s*(?:\n|;)', source)
    if header:
        outputs = re.split(r'[\s,]+', header.group(1).strip('[]').strip())
        if outputs not in (['gt_frame'], ['gt_frame', 'TestVideoFile'], ['TestVideoFile', 'gt_frame']):
            raise ValueError('Unsupported MATLAB function outputs.')
        source = source[header.end():].strip()
    source = re.sub(r'(?:^|\s)end\s*;?\s*$', '', source).strip()
    metadata, allocated, literal_seen, assignments_seen = {}, False, False, False
    allocation = re.compile(r'TestVideoFile\s*=\s*cell\(\s*([1-9][0-9]*)\s*,\s*([1-9][0-9]*)\s*\)\s*;')
    def remove_allocation(match):
        nonlocal allocated
        if allocated or literal_seen or assignments_seen or tuple(map(int, match.groups())) not in ((len(counts), 1), (1, len(counts))):
            raise ValueError('Invalid or repeated TestVideoFile allocation.')
        allocated = True
        return ''
    source = allocation.sub(remove_allocation, source)
    literal = re.compile(r'TestVideoFile\s*=\s*\{([^{}]*)\}\s*;', re.DOTALL)
    def remove_literal(match):
        nonlocal literal_seen
        if metadata or allocated or literal_seen:
            raise ValueError('Repeated TestVideoFile representation.')
        literal_seen = True
        body, position = match.group(1).strip(), 0
        for entry in re.finditer(r"'(Test[0-9]{3})'\s*(?:[,;]|$)", body):
            if body[position:entry.start()].strip():
                raise ValueError('Only literal canonical TestVideoFile names are accepted.')
            metadata[len(metadata) + 1] = entry.group(1)
            position = entry.end()
        if body[position:].strip():
            raise ValueError('Unsupported TestVideoFile cell syntax.')
        return ''
    source = literal.sub(remove_literal, source)
    assignment = re.compile(r"TestVideoFile\s*\{\s*([1-9][0-9]*)\s*\}\s*=\s*'(Test[0-9]{3})'\s*;")
    def remove_assignment(match):
        nonlocal assignments_seen
        if literal_seen:
            raise ValueError('Repeated TestVideoFile representation.')
        assignments_seen = True
        index = int(match.group(1))
        if index in metadata:
            raise ValueError('Duplicate TestVideoFile assignment.')
        metadata[index] = match.group(2)
        return ''
    source = assignment.sub(remove_assignment, source)
    if metadata or allocated or literal_seen or assignments_seen:
        if metadata != {i: sample for i, sample in enumerate(counts, 1)}:
            raise ValueError('TestVideoFile names must cover exactly the numbered input parents.')
    # The original nonexecuting parser rejects every remaining unfamiliar token.
    return source


def parse_interval_annotations(text, expected_frame_counts):
    return parse_gt(normalize_literal_metadata(text, expected_frame_counts), expected_frame_counts)


def load_evaluation_references(input_records, reference_rows, *, include_pixel_masks=False):
    """Open reference values only after a caller has locked all predictions.

    Require original native geometry, a single binary encoding, and exact
    mask/interval equality for every parent before returning any targets.
    """
    if type(include_pixel_masks) is not bool:
        raise ValueError('include_pixel_masks must be Boolean.')
    rows = validate_reference_mapping(input_records, reference_rows)
    intervals = parse_interval_annotations(rows[0]['annotation_file'].read_text(encoding='utf-8'),
                                           {row['sample_id']: row['frame_count'] for row in rows})
    results, positive_levels = {}, set()
    for row in rows:
        targets, retained = [], []
        for index, path in enumerate(row['mask_paths'], 1):
            try:
                with Image.open(path) as image:
                    if getattr(image, 'n_frames', 1) != 1 or image.size != (row['width'], row['height']):
                        raise ValueError('Masks must be single-page and match native input geometry.')
                    if image.mode not in ('1', 'L', 'P'):
                        raise ValueError('Only single-channel binary mask images are supported.')
                    pixels = np.array(image, copy=True)
                    if pixels.ndim != 2 or not np.isin(pixels, [0, 1, 255]).all():
                        raise ValueError('Mask values must be binary 0/1 or 0/255; no implicit thresholding.')
                    positive_levels.update(int(v) for v in np.unique(pixels) if v != 0)
                    if len(positive_levels) > 1:
                        raise ValueError('Positive mask encoding cannot mix 1 and 255.')
                mask = pixels != 0
                targets.append(bool(mask.any()))
                if include_pixel_masks:
                    retained.append(mask)
            except Exception as error:
                raise ValueError(f"Invalid mask for {row['sample_id']} frame {index}: {error}") from error
        target = np.asarray(targets, dtype=np.bool_)
        if not np.array_equal(target, intervals[row['sample_id']]):
            raise ValueError(f"Pixel-mask and interval frame targets disagree for {row['sample_id']}; evaluation stopped.")
        masks = np.stack(retained) if include_pixel_masks else None
        target.setflags(write=False)
        if masks is not None:
            masks.setflags(write=False)
        results[row['sample_id']] = EvaluationReference(row['sample_id'], row['frame_indices'], target,
                                                        row['width'], row['height'], masks)
    return results
