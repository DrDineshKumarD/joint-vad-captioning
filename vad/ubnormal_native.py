"""UBnormal input-only membership, native decode, and dependence metadata.

This module never decodes annotation pixels or parses track/object labels.
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import re
import struct
import zlib


SPLIT_FILES = {
    'train': ('normal_training_video_names.txt', 'abnormal_training_video_names.txt'),
    'val': ('normal_validation_video_names.txt', 'abnormal_validation_video_names.txt'),
    'test': ('normal_test_video_names.txt', 'abnormal_test_video_names.txt'),
}
EXPECTED_COUNTS = {'train': 268, 'val': 64, 'test': 211}
STEM_RE = re.compile(r'(?P<designation>normal|abnormal)_scene_(?P<scene>[1-9][0-9]*)_(?P<suffix>scenario_?[0-9]+(?:_[0-9]+)*(?:_(?:fog|fire|smoke))?)\Z')
INPUT_FIELDS = ('sample_id', 'video_path', 'frame_count', 'width', 'height', 'source_split')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def stat_record(path):
    stat = Path(path).stat()
    return {'device': stat.st_dev, 'inode': stat.st_ino, 'bytes': stat.st_size,
            'mtime_ns': stat.st_mtime_ns}


def opaque_sample_id(relative_path):
    return 'UBnormal_' + hashlib.sha256(str(relative_path).encode('utf-8')).hexdigest()[:20]


def official_membership(dataset_root, expected_counts=None):
    root = Path(dataset_root).resolve()
    expected_counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    rows, seen, split_pins = [], set(), []
    for split, filenames in SPLIT_FILES.items():
        split_rows = []
        for filename in filenames:
            path = root/'splits'/filename
            before, digest = stat_record(path), sha256(path)
            names = path.read_text(encoding='utf-8').splitlines()
            if any(not name or name != name.strip() for name in names):
                raise ValueError('Official split has blank or whitespace-padded membership.')
            for line, name in enumerate(names, 1):
                match = STEM_RE.fullmatch(name)
                expected_designation = 'abnormal' if filename.startswith('abnormal_') else 'normal'
                if not match or match.group('designation') != expected_designation:
                    raise ValueError('Unexpected official UBnormal video stem: ' + name)
                if name in seen:
                    raise ValueError('Official split membership repeats: ' + name)
                seen.add(name)
                relative = Path('Scene' + match.group('scene'))/(name + '.mp4')
                source = root/relative
                if not source.is_file() or source.is_symlink() or source.resolve() != source:
                    raise ValueError('Missing or aliased official source video: ' + str(source))
                split_rows.append({'sample_id': opaque_sample_id(relative.as_posix()),
                    'video_path': str(source), 'relative_video_path': relative.as_posix(),
                    'source_split': split, 'scene_id': int(match.group('scene')),
                    'video_stem': name, 'publisher_video_designation': expected_designation,
                    'membership_file': str(path), 'membership_line_1based': line})
            if stat_record(path) != before or sha256(path) != digest:
                raise ValueError('Official membership file changed while reading.')
            split_pins.append({'path': str(path), 'sha256': digest, 'source_stat': before,
                               'members': len(names)})
        if len(split_rows) != expected_counts[split]:
            raise ValueError('Unexpected official video count for ' + split)
        rows.extend(split_rows)
    listed = {Path(row['video_path']) for row in rows}
    actual = set(root.glob('Scene*/*.mp4'))
    if listed != actual:
        raise ValueError('Raw MP4 membership differs from the six official split files.')
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('Opaque sample ID collision.')
    if len({(Path(row['video_path']).stat().st_dev, Path(row['video_path']).stat().st_ino)
            for row in rows}) != len(rows):
        raise ValueError('Official inputs contain hardlink aliases.')
    return sorted(rows, key=lambda row: row['sample_id']), split_pins


def sanitized_input(row):
    result = {key: row[key] for key in INPUT_FIELDS}
    if result['source_split'] not in SPLIT_FILES:
        raise ValueError('Unknown official split.')
    if any(type(result[key]) is not int or result[key] < 1
           for key in ('frame_count', 'width', 'height')):
        raise ValueError('Input native count and dimensions must be positive integers.')
    return result


def png_ihdr_metadata(path):
    """Read exactly PNG signature/IHDR, never decompress IDAT/pixel values."""
    with Path(path).open('rb') as stream:
        header = stream.read(33)
    if len(header) != 33 or header[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('Malformed PNG signature or truncated IHDR.')
    if struct.unpack('>I', header[8:12])[0] != 13 or header[12:16] != b'IHDR':
        raise ValueError('PNG does not begin with a 13-byte IHDR.')
    if zlib.crc32(header[12:29]) & 0xffffffff != struct.unpack('>I', header[29:33])[0]:
        raise ValueError('PNG IHDR CRC mismatch.')
    width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack('>IIBBBBB', header[16:29])
    if width < 1 or height < 1 or compression != 0 or filtering != 0 or interlace not in (0, 1):
        raise ValueError('Unsupported PNG IHDR metadata.')
    valid_bits = {0: {1, 2, 4, 8, 16}, 2: {8, 16}, 3: {1, 2, 4, 8}, 4: {8, 16}, 6: {8, 16}}
    if color_type not in valid_bits or bit_depth not in valid_bits[color_type]:
        raise ValueError('Invalid PNG color-type/bit-depth combination.')
    return {'width': width, 'height': height, 'bit_depth': bit_depth,
            'color_type': color_type, 'compression_method': compression,
            'filter_method': filtering, 'interlace_method': interlace,
            'annotation_pixel_values_decoded': False}


def reference_metadata(row):
    """Audit mask filenames, PNG headers and full byte hashes; no label decoding."""
    video = Path(row['video_path'])
    directory = video.parent/(row['video_stem'] + '_annotations')
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('Missing or aliased reference directory.')
    masks = {path.name: path for path in directory.glob('*.png')}
    expected = {f'{row["video_stem"]}_{index:04d}_gt.png' for index in range(row['frame_count'])}
    if set(masks) != expected:
        raise ValueError('Mask filename indices do not exactly cover native 0..N-1: ' + row['sample_id'])
    tracks = directory/(row['video_stem'] + '_tracks.txt')
    files = set(directory.iterdir())
    tracks_present = tracks.is_file()
    if row['publisher_video_designation'] == 'abnormal' and not tracks_present:
        raise ValueError('Abnormal video has no track reference.')
    if files != set(masks.values()) | ({tracks} if tracks_present else set()):
        raise ValueError('Unexpected annotation directory membership.')
    metadata_rows, mismatches = [], []
    for name in sorted(masks):
        path = masks[name]
        if path.is_symlink() or not path.is_file():
            raise ValueError('Aliased or non-file mask reference.')
        before, digest = stat_record(path), sha256(path)
        metadata = png_ihdr_metadata(path)
        if stat_record(path) != before:
            raise ValueError('Annotation changed while hashing/header reading.')
        item = {'sample_id': row['sample_id'], 'path': str(path), 'sha256': digest,
            'source_stat': before, 'mask_index_0based': int(name[-11:-7]), **metadata}
        metadata_rows.append(item)
        if metadata['width'] != row['width'] or metadata['height'] != row['height']:
            mismatches.append({'sample_id': row['sample_id'], 'path': str(path),
                'mask_index_0based': item['mask_index_0based'], 'video_width': row['width'],
                'video_height': row['height'], 'mask_width': metadata['width'], 'mask_height': metadata['height']})
    digest = None
    if tracks_present:
        before, digest = stat_record(tracks), sha256(tracks)
        if tracks.is_symlink() or stat_record(tracks) != before:
            raise ValueError('Track reference changed or aliased.')
        metadata_rows.append({'sample_id': row['sample_id'], 'path': str(tracks), 'sha256': digest,
            'source_stat': before, 'track_values_parsed': False})
    mapping = {key: row[key] for key in ('sample_id', 'source_split', 'scene_id', 'video_stem',
        'frame_count', 'width', 'height', 'video_path', 'publisher_video_designation')}
    mapping.update({'mask_directory': str(directory), 'mask_filename_pattern': row['video_stem'] + '_{index:04d}_gt.png',
        'video_name': row['video_stem'], 'is_abnormal': row['publisher_video_designation'] == 'abnormal',
        'annotation_directory': str(directory), 'tracks_path': str(tracks) if tracks_present else None,
        'track_sha256': digest, 'tracks_sha256': digest,
        'mask_index_convention': '0-based, exact contiguous 0..N-1 from filenames only',
        'tracks_file': str(tracks) if tracks_present else None,
        'use': 'separate evaluation/reference gate only; never model inputs',
        'annotation_values_read_in_preparation': False})
    return mapping, metadata_rows, mismatches


def dependence_groups(records):
    """Retain official membership; report scene/byte/full-RGB connected groups."""
    if len({row['sample_id'] for row in records}) != len(records):
        raise ValueError('Repeated native parent ID.')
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
    edges = []
    for relation, key in (('same_publisher_scene', 'scene_id'),
                          ('identical_source_bytes', 'video_sha256'),
                          ('identical_complete_decoded_RGB24_sequence', 'sequence_sha256')):
        groups = collections.defaultdict(list)
        for row in records:
            groups[row[key]].append(row)
        for values in groups.values():
            values = sorted(values, key=lambda row: row['sample_id'])
            for other in values[1:]:
                union(values[0]['sample_id'], other['sample_id'])
                edges.append({'sample_a': values[0]['sample_id'], 'sample_b': other['sample_id'],
                              'relation': relation})
    components = collections.defaultdict(list)
    for row in records:
        components[find(row['sample_id'])].append(row)
    assignments, summaries = [], []
    for values in sorted(components.values(), key=lambda rows: min(row['sample_id'] for row in rows)):
        ids = sorted(row['sample_id'] for row in values)
        group_id = 'UBnormalComponent_' + hashlib.sha256('\n'.join(ids).encode()).hexdigest()[:20]
        summaries.append({'component_id': group_id, 'members': ids,
            'scene_ids': sorted({row['scene_id'] for row in values}),
            'split_counts': dict(collections.Counter(row['source_split'] for row in values))})
        assignments.extend({'sample_id': row['sample_id'], 'component_id': group_id,
                            'scene_id': row['scene_id'], 'source_split': row['source_split']} for row in values)
    by_id = {row['sample_id']: row for row in records}
    identical_cross_split = [edge for edge in edges
        if edge['relation'] != 'same_publisher_scene' and
        by_id[edge['sample_a']]['source_split'] != by_id[edge['sample_b']]['source_split']]
    return {'assignments': sorted(assignments, key=lambda row: row['sample_id']),
            'components': summaries, 'edges': edges, 'identical_cross_split_edges': identical_cross_split,
            'official_membership_preserved': True,
            'scene_groups_are_uncertainty_units_not_scene_disjoint_split_claim': True,
            'recording_independence_certified': False}
