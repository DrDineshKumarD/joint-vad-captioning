"""Sealed TRAIN-only RTFM bags; native RGB features remain an adaptation.

The frozen full-development admission supplies provenance. This module never
calls the original admission loader (which would reopen validation features).
Only the cache builder opens original TRAIN features; training reads the sealed
pooled mmap, verifies its hash once, and copies selected rows to owned CPU data.
"""

import ast
from collections import Counter
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import time
import traceback
import uuid

import numpy as np
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[1]
RECOVERY = ROOT / 'reports/rtfm_verification_recovery_20261027'
SCHEMA = 'rtfm_pooled_training_v1_20261027'
FROZEN_MANIFEST_SHA256 = 'd46e9eeffacea1cbc9e09d398c68edfbc148451b1a41217a828e698a11785064'
EXPECTED_COUNTS = {'train': 1272, 'val': 318}
EXPECTED_TRAIN_LABEL_COUNTS = {0: 625, 1: 647}
CROP_ORDER = ('top_left', 'top_right', 'center', 'bottom_left', 'bottom_right',
              'flip_top_left', 'flip_top_right', 'flip_center', 'flip_bottom_left', 'flip_bottom_right')
FROZEN_PINS = {
    'parent_mapping': {'path': str(ROOT / 'reports/published_baseline_preparation_20261024/protocol_review/parent_mapping.json'), 'sha256': 'f512a35ec91f4ec8f3dfa39cce7f1c6aa011f31be5c3ee5ca84b54521c04f8a4'},
    'loader_admission': {'path': str(RECOVERY / 'loader_admission.json'), 'sha256': 'e233fa4e784bfc0e579c77f8993eec90a211655d93e84cde9eed9788ed6a3c63'},
    'independent_audit': {'path': str(RECOVERY / 'independent_audit/report.json'), 'sha256': 'd8c7230844d091aa84d195cf44bf3e6932483bdf09773ca69547b5f8dcb82bfd'},
    'independent_evidence': {'path': str(RECOVERY / 'independent_audit/evidence_report.json'), 'sha256': '15bd677ebdb4e11f4b344053501a71eb4a94943b0fe6e11bcf7e5f5990f95918'},
    'completion_review': {'path': str(RECOVERY / 'completion_review/report.json'), 'sha256': '815553c9be2b64a61e4baae297c79fdab9d21a7975764ab3b94609364180c69c'},
    'author_utils': {'path': str(ROOT / 'baselines/upstream/RTFM/utils.py'), 'sha256': 'ee2dcf9e3f4466fe7e040f5c0cf01e7a0813515b2d2b1de2d8fa921d2964f62b'},
    'original_development_loader': {'path': str(ROOT / 'vad/rtfm_development_data_20261024.py'), 'sha256': 'fdd34ed5ce36daf25504fadbccb21af720e052906cd7853d9c0fb9930cbd2b3e'},
}
POOLING = {'segments': 32, 'boundary_dtype': 'int64',
           'boundaries': 'numpy.linspace(0,T,33,dtype=int64)',
           'nonempty_bin': 'numpy.mean(feature[start:stop,:],axis=0)',
           'empty_bin': 'feature[start,:]', 'crop_order': list(CROP_ORDER),
           'output_dtype': 'float32', 'output_shape_per_parent': [10, 32, 2048],
           'author_compatibility': 'AST-only process_feat; numpy.int replaced by numpy.int64'}
_HEX = re.compile(r'[0-9a-f]{64}\Z')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _ref(path):
    return {'path': str(Path(path).absolute()), 'sha256': sha256(path)}


def _valid_ref(ref):
    if (not isinstance(ref, dict) or set(ref) != {'path', 'sha256'} or
            not isinstance(ref['path'], str) or not Path(ref['path']).is_absolute() or
            not isinstance(ref['sha256'], str) or not _HEX.fullmatch(ref['sha256'])):
        raise ValueError('Artifact requires an absolute path and SHA256')
    return ref


def _read_pinned(ref):
    _valid_ref(ref)
    payload = Path(ref['path']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref['sha256']:
        raise ValueError(f"Artifact hash mismatch: {ref['path']}")
    return payload


def _json(ref):
    value = json.loads(_read_pinned(ref))
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load_development_metadata(manifest_path, expected_sha256):
    """Admit metadata only; never open val/test records, support or features."""
    _require(expected_sha256 == FROZEN_MANIFEST_SHA256, 'Only the frozen full-development manifest is accepted; no pilot')
    source_ref = {'path': str(Path(manifest_path).absolute()), 'sha256': expected_sha256}
    manifest = _json(source_ref)
    _require(manifest.get('schema_version') == 'rtfm_development_features_v1' and
             manifest.get('purpose') == 'train_validation_only' and
             manifest.get('coverage_scope') == 'full_development' and
             manifest.get('full_development_complete') is True and
             manifest.get('independent_admission_status') == 'full_audit_pass', 'Full development admission required')
    _require(manifest.get('parent_mapping') == FROZEN_PINS['parent_mapping'] and
             manifest.get('independent_admission_audit') == FROZEN_PINS['independent_evidence'], 'Manifest admission provenance disagreement')
    metadata = {key: _json(value) for key, value in FROZEN_PINS.items()
                if key not in ('author_utils', 'original_development_loader')}
    # Pin original code without importing it or touching any original pycache.
    for key in ('author_utils', 'original_development_loader'):
        _read_pinned(FROZEN_PINS[key])
    admission, audit, evidence, review = (metadata[k] for k in
        ('loader_admission', 'independent_audit', 'independent_evidence', 'completion_review'))
    for value in (admission, audit, evidence, review):
        _require(value.get('status') == 'PASS', 'Pinned full admission evidence did not pass')
    for value in (admission, audit, review):
        _require(value.get('development_feature_manifest') == source_ref, 'Admission receipt does not bind this source manifest')
    _require(admission.get('independent_audit') == FROZEN_PINS['independent_audit'] and
             audit.get('independent_evidence') == FROZEN_PINS['independent_evidence'] and
             review.get('loader_admission') == FROZEN_PINS['loader_admission'] and
             review.get('independent_audit') == FROZEN_PINS['independent_audit'] and
             review.get('independent_evidence') == FROZEN_PINS['independent_evidence'], 'Admission evidence chain is incomplete')
    _require(admission.get('parent_counts') == EXPECTED_COUNTS and
             admission.get('full_development_complete') is True and admission.get('pilot_opt_in_used') is False and
             evidence.get('parent_counts') == EXPECTED_COUNTS and
             evidence.get('source_and_artifact_final_hash_closure') is True and
             audit.get('parents_completed') == sum(EXPECTED_COUNTS.values()) and
             audit.get('test_media_or_labels_read') is False and
             review.get('full_development_complete') is True, 'Full admission counts/closure disagreement')
    parents = metadata['parent_mapping'].get('parents')
    rows = manifest.get('entries')
    _require(isinstance(parents, list) and isinstance(rows, list), 'Missing source membership')
    by_id, test_groups, development = {}, set(), set()
    for parent in parents:
        video_id, split = parent.get('video_id'), parent.get('split')
        _require(isinstance(video_id, str) and video_id and video_id not in by_id, 'Duplicate/invalid mapping ID')
        _require(split in ('train', 'val', 'test'), 'Unknown mapping split')
        by_id[video_id] = parent
        if split == 'test':
            test_groups.add(parent.get('content_group'))
        else:
            _require(parent.get('canonical_video_id') == video_id, 'Development alias is forbidden')
            _require(parent.get('binary_label_role') == 'explicit_video_level_development_label', 'Explicit development labels required')
            development.add(video_id)
    counts = Counter(parent['split'] for parent in parents if parent['split'] != 'test')
    _require(dict(counts) == EXPECTED_COUNTS, 'Mapped full development counts disagree')
    evidence_refs = evidence.get('parents')
    _require(isinstance(evidence_refs, list) and len(evidence_refs) == sum(EXPECTED_COUNTS.values()), 'Full parent evidence coverage missing')
    evidence_by_id = {}
    for ref in evidence_refs:
        _valid_ref(ref)
        video_id = Path(ref['path']).stem
        _require(video_id not in evidence_by_id, 'Duplicate parent evidence identity')
        evidence_by_id[video_id] = ref
    _require(set(evidence_by_id) == development, 'Evidence must cover exact development parents')
    seen, groups, paths, feature_hashes, admitted = set(), set(), set(), set(), []
    for ordinal, row in enumerate(rows):
        parent = by_id.get(row.get('video_id'))
        _require(parent is not None and row.get('split') in ('train', 'val'), 'Only development source rows allowed')
        for key in ('split', 'binary_label', 'content_group'):
            _require(row.get(key) == parent.get(key), f'Parent identity disagreement: {key}')
        _require(type(row.get('binary_label')) is int and row['binary_label'] in (0, 1), 'Explicit binary label required')
        group = row.get('content_group')
        _require(isinstance(group, str) and group and group not in test_groups and group not in groups, 'Duplicate/test-overlapping content group')
        _require(row['video_id'] not in seen, 'Duplicate source parent')
        for key in ('feature', 'support', 'record'):
            _valid_ref(row.get(key))
        feature_path = str(Path(row['feature']['path']).resolve())
        _require(feature_path not in paths and row['feature']['sha256'] not in feature_hashes, 'Aliased/duplicate source features')
        seen.add(row['video_id']); groups.add(group); paths.add(feature_path); feature_hashes.add(row['feature']['sha256'])
        if row['split'] != 'train':
            continue
        record = _json(row['record'])
        for key in ('video_id', 'split', 'binary_label', 'content_group'):
            _require(record.get(key) == row[key], 'Training record identity disagreement')
        _require(record.get('video_path') == parent.get('video_path') and
                 record.get('full_video_feature_file') is True and
                 record.get('support_policy') == 'native_stride16_repeat_last_tail_v1' and
                 record.get('feature_dtype') == 'float32' and
                 record.get('crop_order') == list(CROP_ORDER), 'Native full-video training provenance disagreement')
        for key in ('feature', 'support'):
            _require(record.get(key + '_path') == row[key]['path'] and
                     record.get(key + '_sha256') == row[key]['sha256'], f'Record does not bind {key}')
        n = record.get('native_frame_count')
        _require(type(n) is int and n > 0 and record.get('feature_shape') == [(n + 15) // 16, 10, 2048], 'Training feature shape/frame provenance disagreement')
        raw_sha = record.get('raw_sha256')
        _require(isinstance(raw_sha, str) and _HEX.fullmatch(raw_sha), 'Training raw source hash missing')
        parent_evidence = _json(evidence_by_id[row['video_id']])
        _require(parent_evidence.get('status') == 'PASS' and parent_evidence.get('entry') == row and
                 parent_evidence.get('video_id') == row['video_id'] and parent_evidence.get('split') == 'train' and
                 parent_evidence.get('native_frames') == n and parent_evidence.get('snippets') == (n + 15) // 16 and
                 parent_evidence.get('feature_shape') == record['feature_shape'] and
                 parent_evidence.get('native_audit') == record.get('native_audit') and
                 parent_evidence.get('all_feature_values_finite') is True, 'Independent TRAIN parent evidence disagreement')
        assignment = {'path': parent.get('source_assignment_registry_path'), 'sha256': parent.get('source_assignment_registry_sha256')}
        source_input = {'path': parent.get('source_input_manifest_path'), 'sha256': parent.get('source_input_manifest_sha256')}
        for ref in (assignment, source_input):
            _valid_ref(ref)
            _require(metadata['parent_mapping'].get('source_files_sha256', {}).get(ref['path']) == ref['sha256'], 'Model split provenance is not bound by parent mapping')
        admitted.append({'pool_row0': len(admitted), 'source_manifest_ordinal0': ordinal,
            'video_id': row['video_id'], 'split': 'train', 'binary_label': row['binary_label'],
            'content_group': group, 'feature': row['feature'], 'record': row['record'], 'support': row['support'],
            'feature_shape': record['feature_shape'], 'native_frame_count': n,
            'raw_sha256': raw_sha, 'video_path': parent['video_path'],
            'parent_evidence': evidence_by_id[row['video_id']],
            'crop_order': list(CROP_ORDER), 'source_input_manifest': source_input,
            'source_assignment_registry': assignment, 'sample_id': parent.get('sample_id')})
    _require(seen == development and dict(Counter(row['split'] for row in rows)) == EXPECTED_COUNTS, 'Manifest must cover exact full development membership')
    _require(dict(Counter(row['binary_label'] for row in admitted)) == EXPECTED_TRAIN_LABEL_COUNTS, 'Full TRAIN explicit class counts disagree')
    return manifest, metadata['parent_mapping'], {'source_manifest': source_ref,
        'source_pins': FROZEN_PINS, 'train_entries': tuple(admitted)}


def _source_metadata(manifest_path, expected_sha256):
    _, _, provenance = load_development_metadata(manifest_path, expected_sha256)
    return provenance['source_manifest'], provenance['train_entries']


def mean_pool_32(features):
    """Author FP32 arithmetic, including repeated empty bins, in crop order."""
    _require(features.dtype == np.float32 and features.ndim == 3 and
             features.shape[0] > 0 and features.shape[1:] == (10, 2048), 'Expected FP32 [T,10,2048]')
    boundaries = np.linspace(0, len(features), 33, dtype=np.int64)
    output = np.zeros((10, 32, 2048), dtype=np.float32)
    for crop in range(10):
        values = features[:, crop, :]
        for index, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            output[crop, index] = np.mean(values[start:stop, :], axis=0) if start != stop else values[start, :]
    return output


def author_process_feat():
    """Compile only the pinned author function; do not import upstream utils."""
    tree = ast.parse(_read_pinned(FROZEN_PINS['author_utils']).decode('utf-8'))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'process_feat']
    _require(len(functions) == 1, 'Expected one pinned author process_feat')
    class Compatibility(ast.NodeTransformer):
        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == 'np' and node.attr == 'int':
                node.attr = 'int64'
            return self.generic_visit(node)
    module = ast.fix_missing_locations(Compatibility().visit(ast.Module(body=functions, type_ignores=[])))
    namespace = {'np': np}
    exec(compile(module, FROZEN_PINS['author_utils']['path'], 'exec'), namespace)
    return namespace['process_feat']


def _stat(path):
    value = Path(path).stat()
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _rename_noreplace(source, destination):
    """Linux atomic publication; never replace even an empty destination."""
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def prepare_pooled_training_cache(manifest_path, expected_sha256, output_dir, report_dir):
    """Build once, compare all bags to author AST, atomically publish a seal.

    Both destinations must be new. A partial cache is never published. A late
    report/fsync failure may leave a fully sealed cache plus FAIL evidence;
    admission also requires a PASS builder report bound to the exact index.
    Earlier failures preserve staging for diagnosis. No training/GPU executes.
    """
    output, reports = Path(output_dir).absolute(), Path(report_dir).absolute()
    _require(output != reports and output not in reports.parents and reports not in output.parents, 'Output and report directories must be separate')
    reports.mkdir(parents=True, exist_ok=False)
    stage = output.parent / ('.' + output.name + '.staging.' + uuid.uuid4().hex)
    started, completed = time.monotonic(), []
    try:
        _require(not output.exists() and not output.is_symlink(), 'Refuse to overwrite pooled cache')
        source_ref, entries = _source_metadata(manifest_path, expected_sha256)
        # Verify only TRAIN model-input JSONL metadata, never val/test JSONL.
        train_inputs = {json.dumps(entry['source_input_manifest'], sort_keys=True) for entry in entries}
        _require(len(train_inputs) == 1, 'TRAIN source input provenance must be unique')
        input_ref = json.loads(next(iter(train_inputs)))
        payload = _read_pinned(input_ref)
        input_rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
        _require(len(input_rows) == len(entries), 'TRAIN model-input count disagreement')
        input_samples = {row.get('sample_id'): row for row in input_rows}
        _require(len(input_samples) == len(entries) and all(entry['sample_id'] in input_samples for entry in entries), 'TRAIN model split sample membership disagreement')
        _require(all(input_samples[entry['sample_id']].get('video_path') == entry['video_path'] for entry in entries), 'TRAIN model split source path disagreement')
        stage.mkdir(parents=True, exist_ok=False)
        shape = (len(entries), 10, 32, 2048)
        pooled_path = stage / 'pooled_train.npy'
        pooled = np.lib.format.open_memmap(pooled_path, mode='w+', dtype=np.float32, shape=shape)
        author = author_process_feat()
        source_bytes = 0
        with (reports / 'parents.jsonl').open('x', encoding='utf-8') as log:
            for entry in entries:
                tick = time.monotonic()
                feature_path = Path(entry['feature']['path'])
                before = _stat(feature_path)
                _require(sha256(feature_path) == entry['feature']['sha256'], 'TRAIN source feature hash mismatch')
                features = np.load(feature_path, mmap_mode='r', allow_pickle=False)
                _require(isinstance(features, np.memmap) and features.dtype == np.float32 and
                         features.shape == tuple(entry['feature_shape']), 'TRAIN source feature shape/dtype mismatch')
                for start in range(0, len(features), 256):
                    _require(np.isfinite(features[start:start + 256]).all(), 'Non-finite TRAIN source feature')
                bag = mean_pool_32(features)
                reference = np.stack([author(crop, 32) for crop in features.transpose(1, 0, 2)])
                _require(np.array_equal(bag.view(np.uint32), reference.view(np.uint32)), 'Pooled value differs from pinned author AST')
                _require(np.isfinite(bag).all(), 'Non-finite pooled bag')
                _require(_stat(feature_path) == before, 'TRAIN source feature changed during build')
                pooled[entry['pool_row0']] = bag
                source_bytes += before[2]
                finished = dict(entry, pooled_row_sha256=hashlib.sha256(bag.tobytes(order='C')).hexdigest())
                completed.append(finished)
                log.write(json.dumps({'pool_row0': entry['pool_row0'], 'video_id': entry['video_id'],
                    'source_feature_sha256': entry['feature']['sha256'], 'pooled_row_sha256': finished['pooled_row_sha256'],
                    'finite_source_and_pool': True, 'author_AST_bit_exact': True,
                    'source_bytes': before[2], 'elapsed_seconds': time.monotonic() - tick}, sort_keys=True) + '\n')
                log.flush()
                del features, bag, reference
            log.flush(); os.fsync(log.fileno())
        pooled.flush(); del pooled
        with pooled_path.open('rb') as handle:
            os.fsync(handle.fileno())
        os.chmod(pooled_path, 0o444)
        pooled_hash = sha256(pooled_path)
        index = {'schema_version': SCHEMA, 'purpose': 'train_only_pooled_inputs',
            'source_manifest': source_ref, 'source_pins': FROZEN_PINS, 'full_development_complete': True,
            'source_parent_counts': EXPECTED_COUNTS, 'train_label_counts': {str(k): v for k, v in EXPECTED_TRAIN_LABEL_COUNTS.items()},
            'pooling': POOLING, 'entries': completed,
            'pooled_file': {'path': str(output / 'pooled_train.npy'), 'sha256': pooled_hash,
                            'shape': list(shape), 'dtype': 'float32', 'bytes': pooled_path.stat().st_size},
            'builder': _ref(Path(__file__)), 'original_train_feature_hash_checks': len(entries),
            'original_train_feature_finite_checks': len(entries), 'author_AST_bags_compared': len(entries),
            'validation_feature_reads': 0, 'test_artifact_reads': 0, 'detector_training_started': False,
            'created_utc': datetime.now(timezone.utc).isoformat()}
        _write_json(stage / 'index.json', index)
        seal = {'schema_version': SCHEMA, 'status': 'SEALED',
            'index': {'path': str(output / 'index.json'), 'sha256': sha256(stage / 'index.json')},
            'pooled_file': index['pooled_file'], 'source_manifest': source_ref}
        _write_json(stage / 'seal.json', seal)
        for artifact in (stage / 'index.json', stage / 'seal.json'):
            os.chmod(artifact, 0o444)
        _fsync_directory(stage)
        _rename_noreplace(stage, output)
        _fsync_directory(output.parent)
        report = {'status': 'PASS', 'schema_version': SCHEMA, 'source_manifest': source_ref,
            'index': _ref(output / 'index.json'), 'seal': _ref(output / 'seal.json'),
            'pooled_file': index['pooled_file'], 'source_pins': FROZEN_PINS,
            'train_parents': len(entries), 'train_label_counts': index['train_label_counts'],
            'source_feature_bytes_hashed_once': source_bytes, 'source_hash_checks': len(entries),
            'author_AST_bit_exact_bags': len(entries), 'finite_source_and_pool_bags': len(entries),
            'validation_feature_reads': 0, 'test_artifact_reads': 0, 'GPU_used': False,
            'detector_training_started': False, 'elapsed_seconds': time.monotonic() - started,
            'maximum_resident_set_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'completed_utc': datetime.now(timezone.utc).isoformat()}
        _write_json(reports / 'report.json', report)
        _fsync_directory(reports)
        return report
    except BaseException as error:
        _write_json(reports / 'failure.json', {'status': 'FAIL', 'error': str(error),
            'exception': type(error).__name__, 'traceback': traceback.format_exc(),
            'completed_parents': len(completed), 'staging_directory': str(stage),
            'published_output_exists': output.exists(), 'elapsed_seconds': time.monotonic() - started,
            'detector_training_started': False})
        raise


@dataclass(frozen=True)
class PooledTrainingCache:
    index_path: Path
    index_sha256: str
    pooled_path: Path
    pooled_sha256: str
    entries: tuple
    values: np.memmap


def load_pooled_training_cache(index_path, expected_sha256):
    """Check all provenance and the pooled file once, then mmap read-only."""
    path = Path(index_path).absolute()
    index_ref = {'path': str(path), 'sha256': expected_sha256}
    index = _json(index_ref)
    _require(index.get('schema_version') == SCHEMA and index.get('purpose') == 'train_only_pooled_inputs' and
             index.get('full_development_complete') is True and index.get('source_pins') == FROZEN_PINS and
             index.get('pooling') == POOLING, 'Unrecognized/full-admission pooled index required')
    seal = json.loads((path.parent / 'seal.json').read_bytes())
    _require(seal.get('schema_version') == SCHEMA and seal.get('status') == 'SEALED' and
             seal.get('index') == index_ref and seal.get('pooled_file') == index.get('pooled_file') and
             seal.get('source_manifest') == index.get('source_manifest'), 'Pooled index seal disagreement')
    source_ref = index.get('source_manifest', {})
    source_ref, source_entries = _source_metadata(source_ref.get('path', ''), source_ref.get('sha256'))
    entries = index.get('entries')
    _require(isinstance(entries, list) and len(entries) == EXPECTED_COUNTS['train'], 'Pooled TRAIN membership count disagreement')
    for row, original in zip(entries, source_entries):
        _require(isinstance(row, dict) and {k: v for k, v in row.items() if k != 'pooled_row_sha256'} == original and
                 isinstance(row.get('pooled_row_sha256'), str) and _HEX.fullmatch(row['pooled_row_sha256']), 'Pooled parent/source index closure disagreement')
    _require(index.get('source_parent_counts') == EXPECTED_COUNTS and
             index.get('train_label_counts') == {str(k): v for k, v in EXPECTED_TRAIN_LABEL_COUNTS.items()} and
             all(index.get(key) == len(entries) for key in ('original_train_feature_hash_checks', 'original_train_feature_finite_checks', 'author_AST_bags_compared')) and
             index.get('validation_feature_reads') == 0 and index.get('test_artifact_reads') == 0 and
             index.get('detector_training_started') is False, 'Pooled build admission checks disagreement')
    ref = index.get('pooled_file', {})
    pooled_path = path.parent / 'pooled_train.npy'
    shape = (EXPECTED_COUNTS['train'], 10, 32, 2048)
    _require(ref.get('path') == str(pooled_path) and ref.get('shape') == list(shape) and
             ref.get('dtype') == 'float32' and ref.get('bytes') == pooled_path.stat().st_size, 'Pooled file shape/path metadata disagreement')
    before = _stat(pooled_path)
    _require(sha256(pooled_path) == ref.get('sha256'), 'Pooled file SHA256 mismatch')
    values = np.load(pooled_path, mmap_mode='r', allow_pickle=False)
    _require(isinstance(values, np.memmap) and values.shape == shape and values.dtype == np.float32 and
             not values.flags.writeable and _stat(pooled_path) == before, 'Pooled file must remain an unchanged read-only FP32 mmap')
    return PooledTrainingCache(path, expected_sha256, pooled_path, ref['sha256'], tuple(entries), values)


class RTFMPooledTrainingDataset(Dataset):
    """Explicit normal/anomaly bags sharing a single already admitted mmap."""
    def __init__(self, cache, *, is_normal):
        _require(isinstance(cache, PooledTrainingCache) and type(is_normal) is bool,
                 'An admitted pooled cache and explicit bool is_normal are required')
        self.cache = cache
        self.entries = tuple(entry for entry in cache.entries if entry['binary_label'] == int(not is_normal))
        _require(len(self.entries) == EXPECTED_TRAIN_LABEL_COUNTS[int(not is_normal)], 'Separate TRAIN class membership disagreement')

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        entry = self.entries[index]
        # Copy precisely one sampled bag; a writable tensor never aliases mmap.
        owned = np.array(self.cache.values[entry['pool_row0']], dtype=np.float32, copy=True, order='C')
        return torch.from_numpy(owned), torch.tensor(float(entry['binary_label']), dtype=torch.float32)
