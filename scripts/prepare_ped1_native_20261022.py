#!/usr/bin/env python3
"""Prepare prospective supplementary Ped1 inputs; never read reference values."""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vad.frame_data import window_start_indices
from vad.ped1_native import (KNOWN_FAILURE_BYTES, KNOWN_FAILURE_INDEX,
    KNOWN_FAILURE_PARENT, KNOWN_FAILURE_SHA256, MISSING_FRAME_POLICY,
    official_membership, partition_normal_groups, reference_paths_metadata,
    sanitized_input, scan_parent)
from vad.utils import file_hash, write_json


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, sort_keys=True, allow_nan=False)+'\n' for row in rows))


def build_package(dataset_root, output, validation_clips=7, seed=42, *,
                  missing_frame_policy, declared_failure_sha256):
    source = Path(dataset_root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    if source == output or source in output.parents:
        raise ValueError('Prepared artifacts must be outside the raw dataset.')
    if missing_frame_policy != MISSING_FRAME_POLICY or declared_failure_sha256 != KNOWN_FAILURE_SHA256:
        raise ValueError('Explicit frozen missing-frame policy and exact failure SHA256 are required.')
    if validation_clips != 7 or type(validation_clips) is not int or seed != 42 or type(seed) is not int:
        raise ValueError('This prospective package freezes seven whole validation parents and seed42.')
    records, inventory = {'train': [], 'test': []}, []
    for row in official_membership(source):
        scanned, audit = scan_parent(row, missing_frame_policy=missing_frame_policy,
                                     declared_failure_sha256=declared_failure_sha256)
        if (scanned['width'],scanned['height']) != (238,158):
            raise ValueError('Every official Ped1 input parent must have native geometry238x158.')
        records[row['official_split']].append(scanned)
        inventory.extend(audit)
    failures = [row for row in inventory if row['decode_status'] != 'observed']
    if len(inventory) != 14000 or len(failures) != 1:
        raise ValueError('Expected exactly14000 raw positions,13999 observed decodes and one declared failure.')
    failure = failures[0]
    if (failure['sample_id'], failure['native_frame_index_1based'], failure['sha256']) != (
            KNOWN_FAILURE_PARENT, KNOWN_FAILURE_INDEX, KNOWN_FAILURE_SHA256):
        raise ValueError('The only failed input must be the exact prospective declared position.')
    train, val, excluded = partition_normal_groups(records['train'], records['test'], validation_clips, seed)
    splits = {'train': train, 'val': val, 'test': records['test']}
    references = reference_paths_metadata(source, records['test'])
    if (sum(bool(row['pixel_reference_paths']) for row in references) != 10
            or sum(len(row['pixel_reference_paths']) for row in references) != 2000):
        raise ValueError('Expected metadata-only coverage of exactly10 pixel reference directories and2000 mask filenames.')
    affected_starts = [start for start in window_start_indices(200,16,8)
                       if start <= KNOWN_FAILURE_INDEX <= start+15]
    impacted_score_positions = sorted({index for start in affected_starts for index in range(start,start+16)})
    assignments = []
    for split, rows in splits.items():
        for row in rows:
            assignments.append({key: value for key, value in dict(row,split=split).items()
                                if key not in {'frame_paths'}})
    protocol = {
        'protocol': 'ped1_native_imputed_input_v1',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'dataset_root': str(source), 'seed': seed, 'validation_clips_requested': validation_clips,
        'evaluation_role': 'prospective supplementary robustness check; not unmodified native benchmark or recovered frame',
        'missing_frame_policy': missing_frame_policy,
        'known_failure': {'sample_id': KNOWN_FAILURE_PARENT,
            'official_split': 'test', 'native_frame_index_1based': KNOWN_FAILURE_INDEX,
            'path': failure['path'], 'sha256': KNOWN_FAILURE_SHA256,
            'bytes': KNOWN_FAILURE_BYTES, 'input_source_frame_index_1based': 141,
            'input_observed': False, 'endpoint_eligible': False,
            'timeline_position_preserved': True, 'raw_file_modified': False},
        'additional_decode_failures_allowed': 0,
        'known_failure_must_fail_decode': True,
        'missing_frame_scope': 'Only the exact pinned unreadable Test017/142 raw TIFF; every other error is fatal.',
        'native_temporal_axis': 'original1-based positions1..200, with no removal, renumbering or FPS conversion',
        'window_frames': 16, 'stride_frames': 8,
        'tail_policy': 'anchor final full window at end; padding only for parents shorter than16 (none here)',
        'dense_aggregation': 'mean clip probabilities over every native timeline position; validity includes imputed142',
        'endpoint_support': 'exclude only unreadable native Test017142 from all future reported frame metrics',
        'test_native_timeline_positions': 7200, 'test_observed_input_positions': 7199,
        'test_endpoint_eligible_positions': 7199,
        'affected_window_starts_1based': affected_starts,
        'affected_dense_score_positions_1based': impacted_score_positions,
        'imputation_limitation': 'Neighbour replacement may affect window scores129..152, not only the excluded position142.',
        'recommended_future_sensitivity': 'If scoring is later authorized, separately report clean35-parent sensitivity; no scoring now.',
        'spatial_transform': 'full-field RGB float32[0,1], bilinear antialiased resize and centered zero letterbox to224x224; no crop',
        'model_frames': 16, 'model_size': 224, 'native_fps': None,
        'raw_native_width': 238, 'raw_native_height': 158,
        'expected_pixel_reference_directories': 10, 'expected_pixel_reference_filename_pairs': 2000,
        'assignment': 'whole connected exact-raw-sequence or complete-effective-RGB24-sequence groups; deterministic SHA256 rank and exact-count holdout',
        'normal_only_train_validation': True,
        'split_scope': 'parent/content-group disjoint; same fixed camera scene; recording/event independence unestablished',
        'scene_disjoint_split': False,
        'normal_validation_limitation': 'No anomalous validation labels; do not select target anomaly ROC-AUC/AP/recall on this split.',
        'training_limitation': 'Normal-only adaptation requires a normality objective; do not use all-zero anomaly BCE targets.',
        'cross_dataset_overlap_audited': False,
        'test_reference_gate_completed': False,
        'reference_file_contents_read': False, 'reference_pixel_values_decoded': False,
        'test_model_inference_performed': False, 'test_metrics_computed': False,
        'raw_files_modified': False,
        'compatible_loader': 'vad.ped1_native.Ped1ImputedFrameDataset only; generic frame adapters not certified',
        'preparation_script_sha256': file_hash(Path(__file__)),
        'frame_adapter_sha256': file_hash(ROOT/'vad/ped1_native.py'),
    }
    summary = {
        'status': 'prepared_input_only; supplementary protocol; source overlap and reference gates pending',
        'video_counts': {split: len(rows) for split,rows in splits.items()},
        'native_timeline_position_counts': {split: sum(row['frame_count'] for row in rows) for split,rows in splits.items()},
        'observed_input_position_counts': {split: sum(sum(row['input_observed_frame_mask']) for row in rows) for split,rows in splits.items()},
        'endpoint_eligible_position_counts': {split: sum(sum(row['endpoint_frame_mask']) for row in rows) for split,rows in splits.items()},
        'raw_input_positions_inventoried': len(inventory), 'raw_input_positions_decoded': len(inventory)-len(failures),
        'declared_unreadable_positions': 1,
        'train_clip_ids': [row['sample_id'] for row in train],
        'validation_clip_ids': [row['sample_id'] for row in val],
        'test_clip_ids': [row['sample_id'] for row in records['test']],
        'excluded_official_train_aliases_of_test': excluded,
        'cross_split_exact_sequence_overlap': 0,
        'test_parents_with_pixel_reference_filename_coverage': sum(bool(row['pixel_reference_paths']) for row in references),
        'test_pixel_reference_filename_pairs': sum(len(row['pixel_reference_paths']) for row in references),
        'test_annotation_values_read': False, 'test_model_inference_performed': False,
        'test_metrics_computed': False, 'cross_dataset_overlap_audited': False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ped1-package-',dir=output.parent) as temporary:
        package = Path(temporary)/'package'
        package.mkdir()
        for split, rows in splits.items():
            write_rows(package/'inputs'/f'{split}.jsonl', [sanitized_input(row,split) for row in rows])
        write_rows(package/'assignments.jsonl', assignments)
        write_rows(package/'audit/input_frame_hashes.jsonl', inventory)
        write_rows(package/'references/test_mapping.jsonl', references)
        write_json(package/'protocol.json', protocol)
        write_json(package/'summary.json', summary)
        hashes = {str(path.relative_to(package)): file_hash(path)
                  for path in sorted(package.rglob('*')) if path.is_file()}
        write_json(package/'package_hashes.json', hashes)
        package.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=ROOT / 'data/raw/UCSD Ped1')
    parser.add_argument('--output', type=Path, default=ROOT/'datasets/ped1_native_v1')
    parser.add_argument('--missing-frame-policy', required=True, choices=[MISSING_FRAME_POLICY])
    parser.add_argument('--declared-failure-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(build_package(args.dataset_root,args.output,
        missing_frame_policy=args.missing_frame_policy,
        declared_failure_sha256=args.declared_failure_sha256), indent=2))


if __name__ == '__main__':
    main()
