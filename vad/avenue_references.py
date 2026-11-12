"""Isolated Avenue evaluation references; preparation never loads mask values.

The local publisher demo pairs video ``NN.avi`` with ``N_label.mat`` and uses
``volLabel{ii}`` for native video frame ii. The supported format is therefore
one 1-by-N MATLAB cell row, each cell a native H-by-W binary 0/1 mask. Unknown
formats stop evaluation: no squeezing, transposing, resizing or thresholding.
Only ``load_evaluation_references`` reads reference values. Call it only after
predictions and the scoring protocol are frozen. Its tests use synthetic files.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.io import loadmat, whosmat


_INPUT_FIELDS = frozenset({'sample_id', 'video_path', 'frame_count', 'width', 'height', 'source_split'})
_REFERENCE_FIELDS = frozenset({'sample_id', 'annotation_file', 'mat_variable', 'cell_shape', 'matlab_class', 'use'})
_ID = re.compile(r'AvenueTest([0-9]{3})')


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer.')
    return value


def validate_reference_mapping(input_records, reference_rows):
    """Validate metadata and filenames without reading either pixels or masks."""
    for rows in (input_records, reference_rows):
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
            raise ValueError('Inputs and references must be nonempty sequences.')
    inputs, input_paths = {}, set()
    for row in input_records:
        if not isinstance(row, Mapping) or set(row) != _INPUT_FIELDS:
            raise ValueError('Only sanitized native video input fields are accepted.')
        sample = row['sample_id']
        match = _ID.fullmatch(sample) if isinstance(sample, str) else None
        if match is None or sample in inputs or row['source_split'] != 'test':
            raise ValueError('Test IDs must be unique AvenueTest001-style identifiers.')
        number = int(match.group(1))
        if not isinstance(row['video_path'], str):
            raise ValueError('video_path must be an absolute string.')
        path = Path(row['video_path'])
        if not path.is_absolute() or not path.is_file() or path.name != f'{number:02d}.avi':
            raise ValueError('Video filename must match its numbered Avenue test ID.')
        path = path.resolve()
        if path in input_paths:
            raise ValueError('Input paths or symlink aliases cannot repeat.')
        input_paths.add(path)
        inputs[sample] = {'frame_count': _positive_int(row['frame_count'], 'frame_count'),
                          'width': _positive_int(row['width'], 'width'),
                          'height': _positive_int(row['height'], 'height')}
    if set(inputs) != {f'AvenueTest{number:03d}' for number in range(1, len(inputs) + 1)}:
        raise ValueError('Test IDs must be contiguous from AvenueTest001.')
    output, seen, reference_paths = [], set(), set()
    for row in reference_rows:
        if not isinstance(row, Mapping) or set(row) != _REFERENCE_FIELDS:
            raise ValueError('Unexpected or missing reference metadata fields.')
        sample = row['sample_id']
        if not isinstance(sample, str) or sample not in inputs or sample in seen:
            raise ValueError('Reference IDs must uniquely match all input test clips.')
        seen.add(sample)
        metadata = inputs[sample]
        shape = row['cell_shape']
        if (row['mat_variable'] != 'volLabel' or row['matlab_class'] != 'cell' or
                not isinstance(shape, list) or any(type(value) is not int for value in shape) or
                shape != [1, metadata['frame_count']]):
            raise ValueError('Expected a 1-by-native-frame-count volLabel MATLAB cell row.')
        value = row['annotation_file']
        if not isinstance(value, str) or not isinstance(row['use'], str):
            raise ValueError('Reference paths and use notes must be strings.')
        path = Path(value)
        number = int(_ID.fullmatch(sample).group(1))
        if not path.is_absolute() or not path.is_file() or path.name != f'{number}_label.mat':
            raise ValueError('Reference filename must match its numbered test video.')
        path = path.resolve()
        if path in input_paths or path in reference_paths:
            raise ValueError('Reference paths or aliases cannot repeat or alias input videos.')
        reference_paths.add(path)
        output.append({'sample_id': sample, **metadata, 'annotation_file': path})
    if seen != set(inputs):
        raise ValueError('Reference metadata must cover every test input.')
    return sorted(output, key=lambda row: row['sample_id'])


@dataclass(frozen=True)
class EvaluationReference:
    sample_id: str
    frame_indices: tuple[int, ...]
    frame_targets: np.ndarray
    native_width: int
    native_height: int
    pixel_masks: np.ndarray | None


def load_evaluation_references(input_records, reference_rows, *, include_pixel_masks=False):
    """Read native 0/1 cell masks explicitly, after external prediction locking.

    MATLAB linear order is ``volLabel{1}, ..., volLabel{N}``. Since supported
    cell geometry is exactly (1,N), indexing [0, frame_index-1] is explicit.
    Frame anomaly labels are any positive native pixel, including border pixels.
    Actual Avenue masks have deliberately not been loaded during preparation.
    """
    if type(include_pixel_masks) is not bool:
        raise ValueError('include_pixel_masks must be Boolean.')
    rows = validate_reference_mapping(input_records, reference_rows)
    results = {}
    for row in rows:
        path, count = row['annotation_file'], row['frame_count']
        try:
            if whosmat(path) != [('volLabel', (1, count), 'cell')]:
                raise ValueError('Unknown Avenue MATLAB variable schema.')
            content = loadmat(path, variable_names=('volLabel',), squeeze_me=False,
                              struct_as_record=True, verify_compressed_data_integrity=True)
            cells = content.get('volLabel')
            if not isinstance(cells, np.ndarray) or cells.dtype != object or cells.shape != (1, count):
                raise ValueError('Expected an unsqueezed 1-by-N volLabel cell row.')
            targets, retained = [], []
            for frame_index in range(count):
                mask = cells[0, frame_index]
                if (not isinstance(mask, np.ndarray) or mask.shape != (row['height'], row['width']) or
                        mask.dtype.kind not in 'buif' or not np.isfinite(mask).all() or
                        not np.isin(mask, [0, 1]).all()):
                    raise ValueError('Every mask must have exact native geometry and binary 0/1 values.')
                binary = mask.astype(np.bool_, copy=True)
                targets.append(bool(binary.any()))
                if include_pixel_masks:
                    retained.append(binary)
        except Exception as error:
            raise ValueError(f'Invalid Avenue reference {path}: {error}') from error
        labels = np.asarray(targets, dtype=np.bool_)
        labels.setflags(write=False)
        masks = np.stack(retained) if include_pixel_masks else None
        if masks is not None:
            masks.setflags(write=False)
        results[row['sample_id']] = EvaluationReference(row['sample_id'], tuple(range(1, count+1)),
            labels, row['width'], row['height'], masks)
    return results
