"""Label-free schema and Python-file boundary for frozen RTFM test features.

The guard records/limits Python open events in the project and dataset trees.
It is an application check, not an OS sandbox; PyAV/OpenCV's C-level video
opens are separately bound to the validated, explicit source-path allowlist.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
PREPARATION = ROOT / 'reports/rtfm_test_preparation_20261028'
OUTPUT = ROOT / 'cache/rtfm_i3d_test_native_v1_20261028'
REPORT = ROOT / 'reports/rtfm_test_features_20261028'
POLICY = 'native_stride16_repeat_last_tail_v1'
PARENT_KEYS = frozenset(('video_id', 'sample_id', 'split', 'content_group',
    'video_path', 'raw_sha256', 'video_bytes', 'raw_mtime_ns',
    'native_frame_count', 'known_native_timeline'))
IDENTITY_KEYS = tuple(sorted(PARENT_KEYS))
HEX = re.compile(r'[0-9a-f]{64}\Z')
ID = re.compile(r'[A-Za-z0-9_-]+\Z')
FORBIDDEN_KEYS = frozenset(('binary_label', 'category', 'labels', 'label',
    'ground_truth', 'gt', 'targets', 'target', 'parent_mapping',
    'scorer_reference', 'scorer_references', 'annotations'))


def require(value, message):
    if not value:
        raise ValueError(message)


def no_label_fields(value):
    if isinstance(value, dict):
        require(not (set(value) & FORBIDDEN_KEYS), 'Label/scorer field in feature input')
        for child in value.values():
            no_label_fields(child)
    elif isinstance(value, list):
        for child in value:
            no_label_fields(child)


def safe_reference(reference, *, timeline=False):
    require(isinstance(reference, dict) and set(reference) == {'path', 'sha256'}, 'Exact path/SHA reference required')
    path = Path(reference['path']) if isinstance(reference.get('path'), str) else Path('.')
    require(path.is_absolute() and str(path.resolve()) == str(path), 'Reference must be an absolute resolved path')
    require(isinstance(reference.get('sha256'), str) and HEX.fullmatch(reference['sha256']), 'Reference SHA256 malformed')
    if timeline:
        expected = ROOT / 'reports/ucf_dense_preparation_20261023/input_audit/input_parents'
        require(path.parent == expected and path.name.endswith('.timeline.npz'), 'Only known native timeline references allowed')
    return path


def validate_parent(parent):
    require(isinstance(parent, dict) and set(parent) == PARENT_KEYS, 'Exact label-free test parent schema required')
    no_label_fields(parent)
    require(isinstance(parent['video_id'], str) and ID.fullmatch(parent['video_id']), 'Invalid video identity')
    require(isinstance(parent['sample_id'], str) and ID.fullmatch(parent['sample_id']), 'Invalid opaque sample identity')
    require(parent['split'] == 'test', 'Only test media is permitted')
    require(isinstance(parent['content_group'], str) and bool(parent['content_group']), 'Content identity required')
    path = Path(parent['video_path']) if isinstance(parent['video_path'], str) else Path('.')
    require(path.is_absolute() and str(path.resolve()) == str(path) and path.is_relative_to(DATA / 'UCF-Crime'), 'Only explicit UCF-Crime video sources allowed')
    require(path.suffix.lower() in ('.mp4', '.avi'), 'Only video files allowed as raw source')
    require(isinstance(parent['raw_sha256'], str) and HEX.fullmatch(parent['raw_sha256']), 'Invalid raw-source SHA256')
    require(type(parent['video_bytes']) is int and parent['video_bytes'] > 0, 'Invalid source byte count')
    require(type(parent['raw_mtime_ns']) is int and parent['raw_mtime_ns'] >= 0, 'Invalid source mtime')
    require(type(parent['native_frame_count']) is int and parent['native_frame_count'] > 0, 'Invalid native frame count')
    safe_reference(parent['known_native_timeline'], timeline=True)
    return parent


def validate_parent_set(parents):
    require(isinstance(parents, list) and len(parents) == 290, 'Exactly290 test parents required')
    for parent in parents:
        validate_parent(parent)
    for key in ('video_id', 'sample_id', 'video_path'):
        require(len({parent[key] for parent in parents}) == 290, 'Duplicate test identity/path')
    require(len({parent['raw_sha256'] for parent in parents}) == 289, 'Expected official290/unique289 exact-content support')
    require(sum(parent['native_frame_count'] for parent in parents) == 1111808, 'Native test frame total changed')
    return {'parent_counts': {'test': 290}, 'native_frames': 1111808,
        'snippets': sum((parent['native_frame_count'] + 15) // 16 for parent in parents),
        'padding_positions': sum((-parent['native_frame_count']) % 16 for parent in parents),
        'unique_raw_contents': 289}


class FileBoundary:
    def __init__(self, allowed_reads, output_roots, *, raw_sources=(), read_roots=()):
        self.allowed_reads = {str(Path(path).resolve()) for path in (*allowed_reads, *raw_sources)}
        self.output_roots = tuple(Path(path).resolve() for path in output_roots)
        self.read_roots = tuple(Path(path).resolve() for path in read_roots)
        self.reads = set()
        self.rejected = []

    def inspect(self, filename, mode='r', flags=0):
        if not isinstance(filename, (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(filename)).resolve()
        if not (path.is_relative_to(ROOT) or path.is_relative_to(DATA)):
            return
        # os.open emits a None mode and integer flags; Python open emits mode.
        reading = ('r' in mode or '+' in mode) if isinstance(mode, str) else (flags & os.O_ACCMODE) != os.O_WRONLY
        writing = any(letter in mode for letter in 'wax+') if isinstance(mode, str) else (flags & os.O_ACCMODE) != os.O_RDONLY
        output = any(path.is_relative_to(root) for root in self.output_roots)
        read_root = any(path.is_relative_to(root) for root in self.read_roots)
        permitted = (not reading or str(path) in self.allowed_reads or output or read_root) and (not writing or output)
        if not permitted:
            self.rejected.append(str(path))
            raise PermissionError(f'RTFM feature boundary denied Python open: {path}')
        if reading:
            self.reads.add(str(path))

    def hook(self, event, args):
        if event == 'open':
            self.inspect(*args)

    def install(self):
        sys.addaudithook(self.hook)
        return self

    def evidence(self):
        payload = '\n'.join(sorted(self.reads)).encode()
        return {'python_open_guard_active': True,
            'allowed_project_or_dataset_python_read_paths': sorted(self.reads),
            'allowed_python_read_path_set_sha256': hashlib.sha256(payload).hexdigest(),
            'rejected_python_paths': list(self.rejected),
            'scope': 'Python open events; native decoder opens separately restricted to validated explicit video paths. No OS-level isolation claim.'}
