"""Representation-only reader for literal UCSD cell-struct append annotations.

The original inference, predictions, interval parser and reference readers stay
immutable. This adapter is separately versioned after the first strict reader
rejected publisher metadata syntax, before any test metric was computed. It
translates only literal ordered append records into the original gt_frame cell
syntax and retains the original native mask and exact-agreement requirements.
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image

from .ped2_references import (
    EvaluationReference, _counts, parse_interval_annotations as parse_original_intervals,
    validate_reference_mapping,
)


def parse_interval_annotations(text, expected_frame_counts):
    """Parse exactly ``TestVideoFile={};`` then literal end+1.gt_frame appends.

    Append position, starting at one, maps to the complete canonical TestNNN
    input sequence. Bracket expressions are forwarded unchanged to the original
    restricted interval parser. No MATLAB expression is evaluated, including
    the literal end+1 marker; it is accepted only as fixed structural syntax.
    No other fields, headers, assignments, calls, names or indexing are allowed.
    """
    counts = _counts(expected_frame_counts)
    if not isinstance(text, str) or '\x00' in text:
        raise ValueError('Annotation text must be a string without NUL characters.')
    source = '\n'.join(line.split('%', 1)[0] for line in text.splitlines()).strip()
    initializer = re.match(r'TestVideoFile\s*=\s*\{\s*\}\s*;', source)
    if initializer is None:
        raise ValueError('Require one literal empty TestVideoFile cell initializer.')
    source = source[initializer.end():].strip()
    expression = re.compile(
        r'TestVideoFile\s*\{\s*end\s*\+\s*1\s*\}\s*\.\s*gt_frame\s*=\s*(\[[^\[\]]*\])\s*;')
    entries, position = [], 0
    for match in expression.finditer(source):
        if source[position:match.start()].strip():
            raise ValueError('Only ordered literal TestVideoFile{end+1}.gt_frame appends are supported.')
        entries.append(match.group(1))
        position = match.end()
    if source[position:].strip():
        raise ValueError('Unsupported cell-struct annotation syntax; nothing was executed.')
    if len(entries) != len(counts):
        raise ValueError('Literal append count must cover the exact complete canonical test split.')
    canonical = '\n'.join(f'gt_frame{{{i}}}={entry};' for i, entry in enumerate(entries, 1))
    return parse_original_intervals(canonical, counts)


def load_evaluation_references(input_records, reference_rows, *, include_pixel_masks=False):
    """Open native references only after separately frozen format and predictions.

    This loop preserves the original reader's geometry, image mode, binary
    encoding, foreground and interval-agreement gates without relaxation.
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
