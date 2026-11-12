"""Prospective, target-free Ped1 inputs with one pinned imputed input position.

This is an explicitly supplementary imputed-input protocol, not recovery of the
unreadable source frame or an unmodified native benchmark. Native positions are
always retained as 1..N. Only Test017 position 142 may use observed position 141,
and only after its exact, declared raw SHA256 has failed complete image decode.
All annotation handling here is filename/stat metadata only; no values are read.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .frame_data import _positive_integer, index_files, numeric_frame_index, window_start_indices
from .native_dense_data import _geometry_options
from .ped2_frame_data import resize_and_letterbox
from .utils import file_hash


MISSING_FRAME_POLICY = "previous_neighbor_only_for_declared_known_failure"
KNOWN_FAILURE_SHA256 = "87af0e983ab9a8cc36e5e3ac0f46b1f07ce2e94e85e0f98a3235d0dc31a7a71e"
KNOWN_FAILURE_BYTES = 38068
KNOWN_FAILURE_PARENT = "Test017"
KNOWN_FAILURE_INDEX = 142
INPUT_FIELDS = frozenset({"sample_id", "frame_paths", "frame_indices", "frame_count",
    "width", "height", "input_frame_indices", "input_observed_frame_mask", "endpoint_frame_mask"})
OPTIONAL_INPUT_FIELDS = frozenset({"source_split"})


def source_stat(path):
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev, "inode": stat.st_ino}


def _declared_policy(policy, digest):
    if policy != MISSING_FRAME_POLICY:
        raise ValueError("Explicitly declare the frozen Ped1 missing-frame policy.")
    if digest != KNOWN_FAILURE_SHA256:
        raise ValueError("The declared failure SHA256 does not match the frozen known failure.")


def official_membership(dataset_root, *, expected_counts=None):
    """Read official input filenames only; disallow links, gaps and extra inputs.

    Production preparation always uses the fixed 34/36 parent counts and 200
    frames per parent. The optional counts support small synthetic unit fixtures.
    Annotation directories and hidden transfer metadata are not input parents.
    """
    root = Path(dataset_root).expanduser().resolve()
    counts = {"train": 34, "test": 36} if expected_counts is None else expected_counts
    records = []
    seen_inode = set()
    for split, folder in (("train", "Train"), ("test", "Test")):
        directory = root / folder
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Missing or aliased official split directory.")
        expected = {f"{folder}{i:03d}" for i in range(1, counts[split] + 1)}
        actual = {p.name for p in directory.iterdir()
                  if not p.name.startswith('.') and p.name.startswith(folder)
                  and p.name[len(folder):].isdigit()}
        if actual != expected:
            raise ValueError("Unexpected official parent membership for " + folder)
        for name in sorted(actual):
            parent = directory / name
            if parent.is_symlink() or not parent.is_dir():
                raise ValueError("Aliased or non-directory official parent.")
            paths = index_files(parent, (".tif", ".tiff"))
            if len(paths) != 200:
                raise ValueError("Every Ped1 parent must retain exactly 200 native input positions.")
            for path in paths:
                if path.is_symlink():
                    raise ValueError("Input frame symbolic links are forbidden.")
                stat = source_stat(path)
                identity = (stat['device'], stat['inode'])
                if identity in seen_inode:
                    raise ValueError("Input frames cannot be hardlink aliases.")
                seen_inode.add(identity)
            records.append({"sample_id": name, "official_split": split,
                "frame_paths": [str(path) for path in paths],
                "frame_indices": list(range(1, 201)), "frame_count": 200})
    return records


def scan_parent(row, *, missing_frame_policy, declared_failure_sha256):
    """Fully decode each raw input, inventory bytes, and retain native positions.

    A known failed TIFF is still hashed and retained in ``frame_paths``. The
    input map, rather than that raw file, selects its immediate previous frame.
    Additional failures and changed dimensions or input bytes fail closed.
    """
    _declared_policy(missing_frame_policy, declared_failure_sha256)
    count = _positive_integer(row['frame_count'], 'frame_count')
    if row['frame_indices'] != list(range(1, count + 1)) or len(row['frame_paths']) != count:
        raise ValueError("Native input positions must remain contiguous and unchanged.")
    raw_sequence = hashlib.sha256(f"ped1-ordered-raw-v1|{count}|".encode())
    effective_sequence = hashlib.sha256(f"ped1-effective-RGB24-v1|{count}|".encode())
    dimensions, previous_rgb_hash = None, None
    inventory, mapping, observed = [], [], []
    for index, filename in enumerate(row['frame_paths'], 1):
        path = Path(filename)
        if not path.is_absolute() or not path.is_file() or path.is_symlink():
            raise ValueError("Every raw input must be an absolute, unaliased file.")
        if numeric_frame_index(path) != index or path.parent.name != row['sample_id']:
            raise ValueError("Raw frame filename and declared native position disagree.")
        before = source_stat(path)
        digest = file_hash(path)
        known_slot = (row['sample_id'] == KNOWN_FAILURE_PARENT and row['official_split'] == 'test'
                      and index == KNOWN_FAILURE_INDEX)
        if known_slot and (digest != declared_failure_sha256 or before['bytes'] != KNOWN_FAILURE_BYTES):
            raise ValueError("Known failed input bytes changed; freeze a new policy before use.")
        decode_error, pixels, size = None, None, None
        try:
            with Image.open(path) as image:
                if getattr(image, 'n_frames', 1) != 1:
                    raise ValueError("Only single-frame TIFF inputs are supported.")
                size = image.size
                image.load()
                pixels = np.array(image.convert('RGB'), dtype=np.uint8, copy=True)
        except Exception as error:
            decode_error = f"{type(error).__name__}: {error}"
        if source_stat(path) != before or file_hash(path) != digest:
            raise ValueError("Raw input changed while it was hashed and decoded.")
        raw_sequence.update(bytes.fromhex(digest))
        if decode_error is not None:
            if not known_slot or previous_rgb_hash is None or count != 200:
                raise ValueError(f"Unexpected raw frame decode failure at {row['sample_id']}/{index}: {decode_error}")
            source_index, is_observed, rgb_hash = index - 1, False, None
            effective_rgb_hash = previous_rgb_hash
        else:
            if known_slot:
                raise ValueError("The declared known failure decoded successfully; review the policy before use.")
            if dimensions is None:
                dimensions = size
            if size != dimensions:
                raise ValueError("Decoded dimensions change within the input parent.")
            source_index, is_observed = index, True
            rgb_hash = hashlib.sha256(pixels.tobytes(order='C')).hexdigest()
            effective_rgb_hash = previous_rgb_hash = rgb_hash
        effective_sequence.update(bytes.fromhex(effective_rgb_hash))
        mapping.append(source_index)
        observed.append(is_observed)
        inventory.append({"sample_id": row['sample_id'], "official_split": row['official_split'],
            "native_frame_index_1based": index, "path": str(path), "sha256": digest,
            "source_stat": before, "decode_status": 'observed' if is_observed else 'declared_unreadable',
            "decode_error": decode_error, "decoded_rgb24_sha256": rgb_hash,
            "effective_rgb24_sha256": effective_rgb_hash,
            "input_source_frame_index_1based": source_index,
            "input_observed": is_observed, "source_bytes_rehashed_after_decode": True})
    if dimensions is None:
        raise ValueError("No observed image dimensions.")
    return ({**row, 'width': dimensions[0], 'height': dimensions[1],
        'input_frame_indices': mapping, 'input_observed_frame_mask': observed,
        'endpoint_frame_mask': observed.copy(),
        'sequence_sha256': raw_sequence.hexdigest(),
        'effective_rgb24_sequence_sha256': effective_sequence.hexdigest()}, inventory)


def partition_normal_groups(records, test_records, validation_clips=7, seed=42):
    """Deterministic whole exact-content components from official normal train.

    Exact raw-sequence OR effective full-RGB sequence aliases stay together. A
    train component matching any test sequence is excluded. This certifies no
    scene/recording independence: Ped1 depicts the same fixed surveillance scene.
    """
    _positive_integer(validation_clips, 'validation_clips')
    if type(seed) is not int or len({row['sample_id'] for row in records}) != len(records):
        raise ValueError("Unique parent IDs and an integer split seed are required.")
    keys = ('sequence_sha256', 'effective_rgb24_sequence_sha256')
    parent = {row['sample_id']: row['sample_id'] for row in records}
    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    for key in keys:
        groups = defaultdict(list)
        for row in records:
            groups[row[key]].append(row['sample_id'])
        for ids in groups.values():
            for other in ids[1:]:
                union(ids[0], other)
    groups = defaultdict(list)
    for row in records:
        groups[find(row['sample_id'])].append(row)
    test_hashes = {key: {row[key] for row in test_records} for key in keys}
    excluded, eligible = [], []
    for rows in groups.values():
        if any(row[key] in test_hashes[key] for row in rows for key in keys):
            excluded.extend(row['sample_id'] for row in rows)
        else:
            eligible.append(sorted(rows, key=lambda row: row['sample_id']))
    def group_rank(rows):
        signatures = sorted({f"{key}:{row[key]}" for row in rows for key in keys})
        return hashlib.sha256((f"ped1-normal-val-v1|seed{seed}|" + '|'.join(signatures)).encode()).hexdigest()
    ranked = sorted(eligible, key=group_rank)
    # Subset-sum supports a feasible exact holdout without splitting a component.
    choices = {0: ()}
    for group_index, rows in enumerate(ranked):
        for count, selected in sorted(list(choices.items()), reverse=True):
            total = count + len(rows)
            if total <= validation_clips and total not in choices:
                choices[total] = selected + (group_index,)
    if validation_clips not in choices or validation_clips >= sum(map(len, ranked)):
        raise ValueError("Cannot create the requested whole-content-group normal validation holdout.")
    selected = set(choices[validation_clips])
    train = [row for i, rows in enumerate(ranked) if i not in selected for row in rows]
    val = [row for i, rows in enumerate(ranked) if i in selected for row in rows]
    return sorted(train, key=lambda r: r['sample_id']), sorted(val, key=lambda r: r['sample_id']), sorted(excluded)


def sanitized_input(row, split):
    if split not in ('train', 'val', 'test'):
        raise ValueError("Unknown input split.")
    return {**{key: row[key] for key in INPUT_FIELDS}, 'source_split': split}


def reference_paths_metadata(dataset_root, test_records):
    """List temporal/mask reference paths only; do not open/hash their contents."""
    source = Path(dataset_root).resolve()
    temporal = source/'Test/UCSDped1.m'
    if not temporal.is_file() or temporal.is_symlink():
        raise ValueError("Missing or aliased temporal reference path.")
    rows = []
    for row in test_records:
        directory = source/'Test'/(row['sample_id'] + '_gt')
        masks = []
        if directory.exists():
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError("Aliased/non-directory pixel reference path.")
            masks = index_files(directory, ('.bmp',))
            if len(masks) != row['frame_count'] or any(path.is_symlink() for path in masks):
                raise ValueError("Pixel reference filename coverage differs from native positions.")
        rows.append({'sample_id': row['sample_id'], 'frame_count': row['frame_count'],
            'frame_indices': row['frame_indices'], 'temporal_annotation_path': str(temporal),
            'temporal_annotation_source_stat': source_stat(temporal),
            'pixel_reference_paths': [str(path) for path in masks],
            'pixel_reference_filename_coverage_available': bool(masks),
            'use': 'separate future reference gate only; never model inputs',
            'reference_file_contents_read': False, 'reference_pixel_values_decoded': False})
    return rows


class Ped1ImputedFrameDataset(Dataset):
    """Full-field windows that separate native support from input observation.

    ``valid_frame_mask`` denotes native timeline support, so it remains true for
    position142. ``input_observed_frame_mask`` is false there and padding;
    ``imputed_frame_mask`` is true only at position142. Native indices never
    change; ``endpoint_frame_mask`` excludes142 from future metrics and
    ``input_source_frame_indices`` explicitly records142→141. Existing
    generic frame loaders are intentionally not declared compatible.
    """
    def __init__(self, records, video_config, window_frames=16, stride_frames=8, *,
                 missing_frame_policy, declared_failure_sha256):
        _declared_policy(missing_frame_policy, declared_failure_sha256)
        self.window_frames = _positive_integer(window_frames, 'window_frames')
        self.stride_frames = _positive_integer(stride_frames, 'stride_frames')
        self.size = _geometry_options(video_config, self.window_frames, self.stride_frames)
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise ValueError("records must be target-free mappings.")
        self.records, self._windows = [], []
        seen_ids, seen_paths, seen_inodes = set(), set(), set()
        for record_index, original in enumerate(records):
            if not isinstance(original, Mapping) or set(original)-INPUT_FIELDS-OPTIONAL_INPUT_FIELDS or INPUT_FIELDS-set(original):
                raise ValueError("Invalid target-free Ped1 record fields; labels/references are forbidden.")
            row = dict(original)
            name = row['sample_id']
            if not isinstance(name, str) or not name or name in seen_ids:
                raise ValueError("Every parent ID must be a unique nonempty string.")
            seen_ids.add(name)
            count = _positive_integer(row['frame_count'], 'frame_count')
            for key in ('width', 'height'):
                _positive_integer(row[key], key)
            indices, mapping, observed = row['frame_indices'], row['input_frame_indices'], row['input_observed_frame_mask']
            if (not isinstance(indices, list) or any(type(i) is not int for i in indices)
                    or indices != list(range(1, count+1))):
                raise ValueError("frame_indices must retain native1..N positions.")
            if (not isinstance(mapping, list) or len(mapping) != count or any(type(i) is not int for i in mapping)
                    or not isinstance(observed, list) or len(observed) != count
                    or any(type(value) is not bool for value in observed)):
                raise ValueError("Explicit integer input mapping and Boolean observation mask are required.")
            expected_mapping, expected_observed = indices.copy(), [True]*count
            if name == KNOWN_FAILURE_PARENT:
                if count != 200 or row.get('source_split') != 'test':
                    raise ValueError("Only official Test017 may carry the declared imputed position.")
                expected_mapping[141], expected_observed[141] = 141, False
            if mapping != expected_mapping or observed != expected_observed:
                raise ValueError("Only the declared Test017 native142→input141 mapping is permitted.")
            if (not isinstance(row['endpoint_frame_mask'], list)
                    or any(type(value) is not bool for value in row['endpoint_frame_mask'])
                    or row['endpoint_frame_mask'] != expected_observed):
                raise ValueError("Future endpoint support must exclude only the unreadable native position.")
            if 'source_split' in row and row['source_split'] not in ('train', 'val', 'test'):
                raise ValueError("Unknown source split.")
            paths = row['frame_paths']
            if not isinstance(paths, list) or len(paths) != count or any(not isinstance(p, str) for p in paths):
                raise ValueError("frame_paths must retain every raw native path.")
            parsed = [Path(path) for path in paths]
            if (any(not p.is_absolute() or not p.is_file() or p.is_symlink() for p in parsed)
                    or len({p.parent for p in parsed}) != 1
                    or parsed[0].parent.name != name
                    or [numeric_frame_index(p) for p in parsed] != indices):
                raise ValueError("Raw input paths must be unaliased, ordered native positions within one parent.")
            for path in parsed:
                identity = (path.stat().st_dev, path.stat().st_ino)
                if path.resolve() in seen_paths or identity in seen_inodes:
                    raise ValueError("Raw input frame aliases are forbidden.")
                seen_paths.add(path.resolve())
                seen_inodes.add(identity)
            if name == KNOWN_FAILURE_PARENT:
                failed = parsed[141]
                if file_hash(failed) != declared_failure_sha256 or failed.stat().st_size != KNOWN_FAILURE_BYTES:
                    raise ValueError("The declared unreadable raw input SHA256/size changed.")
                before = source_stat(failed)
                failed_decode = False
                try:
                    with Image.open(failed) as image:
                        image.load()
                        image.convert('RGB').load()
                except Exception:
                    failed_decode = True
                if source_stat(failed) != before or file_hash(failed) != declared_failure_sha256:
                    raise ValueError("Known failed raw input changed while its decoder status was checked.")
                if not failed_decode:
                    raise ValueError("The declared known failure decoded successfully; review the policy before use.")
            row['frame_paths'] = tuple(parsed)
            self.records.append(row)
            self._windows.extend((record_index, start) for start in window_start_indices(count, self.window_frames, self.stride_frames))

    def __len__(self):
        return len(self._windows)

    def __getitem__(self, index):
        record_index, start = self._windows[index]
        row = self.records[record_index]
        end = min(start+self.window_frames-1, row['frame_count'])
        native = list(range(start, end+1))
        sources = [row['input_frame_indices'][i-1] for i in native]
        observed = [row['input_observed_frame_mask'][i-1] for i in native]
        frames, cache = [], {}
        for native_index, source_index in zip(native, sources):
            try:
                if source_index not in cache:
                    with Image.open(row['frame_paths'][source_index-1]) as image:
                        if getattr(image, 'n_frames', 1) != 1 or image.size != (row['width'], row['height']):
                            raise ValueError("Input image page/geometry differs from the audited input.")
                        image.load()
                        pixels = np.array(image.convert('RGB'), dtype=np.uint8, copy=True)
                    rgb = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
                    cache[source_index] = resize_and_letterbox(rgb, self.size)
                frames.append(cache[source_index])
            except Exception as error:
                raise RuntimeError(f"Ped1 input decode failed at native {row['sample_id']}/{native_index}, source {source_index}: {error}") from error
        padding = self.window_frames-len(native)
        result = {'sample_id': row['sample_id'], 'video': torch.stack(frames+[frames[-1]]*padding, dim=1),
            'original_frame_indices': torch.tensor(native+[end]*padding, dtype=torch.int64),
            'input_source_frame_indices': torch.tensor(sources+[sources[-1]]*padding, dtype=torch.int64),
            'valid_frame_mask': torch.tensor([True]*len(native)+[False]*padding, dtype=torch.bool),
            'repeated_frame_mask': torch.tensor([False]*len(native)+[True]*padding, dtype=torch.bool),
            'input_observed_frame_mask': torch.tensor(observed+[False]*padding, dtype=torch.bool),
            'endpoint_frame_mask': torch.tensor([row['endpoint_frame_mask'][i-1] for i in native]+[False]*padding, dtype=torch.bool),
            'imputed_frame_mask': torch.tensor([not x for x in observed]+[False]*padding, dtype=torch.bool),
            'clip_start_frame': start, 'clip_end_frame': end}
        if 'source_split' in row:
            result['source_split'] = row['source_split']
        return result
