#!/usr/bin/env python3
"""Separately frozen representation-only Ped2 annotation scoring adapter.

All original predictions, inference code and failed scoring evidence remain
unchanged. The original locked prediction validator is reused without bypass.
Only the publisher's literal cell-struct metadata representation is translated;
mask semantics, interval boundaries, model comparisons and metrics are unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_ped2_locked import (
    _add_pin, _fresh, _snapshot, _stable_pin, _verify_stable,
    load_locked_predictions, now, put_json, read_json, read_jsonl, verify_pins,
)
from vad.utils import file_hash, write_json

EXPECTED_FORMAT = {
    'format_version': 1,
    'purpose': 'ped2_literal_struct_annotation_format_adapter',
    'representation': 'TestVideoFile_empty_cell_then_literal_end_plus_one_gt_frame_structs',
    'append_order_mapping': 'canonical_Test001_through_Test012',
    'expected_parent_count': 12,
    'interval_semantics': 'unchanged_one_based_inclusive_literal_parser',
    'mask_semantics': 'unchanged_native_binary_exact_interval_agreement',
    'semantic_changes_allowed': False,
    'source_model_or_score_changes_allowed': False,
    'original_metric_started': False,
    'original_metric_computed': False,
}


def audit_format_files(args, registry):
    """Freeze new syntax-only implementation and bind the sealed predictions."""
    config_path, protocol_path = Path(args.format_config).resolve(), Path(args.format_protocol).resolve()
    configuration = read_json(config_path)
    if any(configuration.get(k) != v or type(configuration.get(k)) is not type(v)
           for k, v in EXPECTED_FORMAT.items()):
        raise ValueError('Format adapter configuration changes the fixed representation or target semantics.')
    registry_path = Path(args.inference_directory).resolve() / 'prediction_registry.json'
    if configuration.get('original_prediction_registry_sha256') != file_hash(registry_path):
        raise ValueError('Format adapter must use the unchanged, fully sealed original predictions.')
    if not protocol_path.is_file() or not protocol_path.read_text().strip():
        raise ValueError('A nonempty separately fixed syntax-only format protocol is required.')
    for name, value in (('original_inference_directory', args.inference_directory),
                        ('new_scoring_directory', args.output_directory)):
        declared = configuration.get(name)
        if (not isinstance(declared, str) or not Path(declared).is_absolute()
                or Path(declared).resolve() != Path(value).resolve()):
            raise ValueError('CLI paths differ from the preserved format-adapter provenance.')
    failed_name = configuration.get('preserved_failed_scoring_directory')
    if not isinstance(failed_name, str) or not Path(failed_name).is_absolute():
        raise ValueError('A preserved original failed scoring directory is required.')
    failed = Path(failed_name).resolve()
    if failed in (Path(args.inference_directory).resolve(), Path(args.output_directory).resolve()):
        raise ValueError('The original failed scoring evidence must remain separate and unchanged.')
    old_status_path, old_lock_path = failed / 'status.json', failed / 'evaluation_lock.json'
    if (file_hash(old_status_path) != configuration.get('preserved_failed_status_sha256')
            or file_hash(old_lock_path) != configuration.get('original_evaluation_lock_sha256')):
        raise ValueError('The original failed scoring status or pre-reference lock changed.')
    old_status, old_lock = read_json(old_status_path), read_json(old_lock_path)
    if (old_status.get('status') != 'failed'
            or any(old_status.get(name) is not False for name in (
                'anomaly_metrics_started', 'anomaly_metrics_completed', 'anomaly_metrics_computed'))
            or old_lock.get('test_targets_read_at_lock') is not False
            or old_lock.get('prediction_registry_sha256') != configuration['original_prediction_registry_sha256']
            or (failed / 'reference_integrity.json').exists() or (failed / 'results.json').exists()):
        raise ValueError('The preserved first scoring attempt must have stopped before reference integrity or any metric.')
    pins = {}
    for path in (config_path, protocol_path, old_status_path, old_lock_path, ROOT / 'vad/ped2_reference_struct_adapter.py',
                 ROOT / 'scripts/score_ped2_locked_struct_annotations.py',
                 ROOT / 'tests/test_ped2_struct_adapter.py',
                 ROOT / 'tests/test_ped2_struct_protocol_audit.py'):
        _add_pin(pins, path)
    return configuration, pins


def run_scoring(args):
    started = time.monotonic()
    registry, plan, rows, predictions, artifact_pins = load_locked_predictions(args.inference_directory)
    format_configuration, format_pins = audit_format_files(args, registry)
    scoring_source_pins = {**plan['pinned_files'], **format_pins}
    config = plan['configuration']
    package = Path(config['package'])
    reference_mapping = package / 'references/test_mapping.jsonl'
    package_registry = read_json(package / 'package_hashes.json')
    _add_pin(artifact_pins, reference_mapping, package_registry.get('references/test_mapping.jsonl'))
    output = _fresh(args.output_directory)
    opened = False
    metrics_started = False
    metrics_completed = False
    try:
        snapshots = _snapshot(format_pins, output)
        verify_pins(snapshots)
        # Explicit evaluation-only imports occur after the immutable six-model
        # prediction registry and every saved raw overlap mean have been checked.
        from vad.ped2_reference_struct_adapter import load_evaluation_references
        from vad.ped2_references import validate_reference_mapping
        reference_rows = read_jsonl(reference_mapping)
        checked = validate_reference_mapping(rows, reference_rows)
        reference_pins, reference_states = {}, {}
        for row in checked:
            _stable_pin(reference_pins, reference_states, row['annotation_file'])
            for path in row['mask_paths']:
                _stable_pin(reference_pins, reference_states, path)
        original_annotation = read_json(package / 'protocol.json')['test_annotation_sha256']
        if len({r['annotation_file'] for r in checked}) != 1 or any(
                reference_pins[str(r['annotation_file'])] != original_annotation for r in checked):
            raise ValueError('Publisher annotation file differs from the original prepared hash.')
        evaluation_lock = {'purpose': 'ped2_struct_v2_scoring_lock_before_reference_values', 'created_utc': now(),
            'prediction_registry_sha256': file_hash(Path(args.inference_directory) / 'prediction_registry.json'),
            'prediction_artifact_pins': artifact_pins, 'reference_file_pins': reference_pins,
            'reference_file_stat_before_read': reference_states,
            'source_input_implementation_pins': scoring_source_pins,
            'format_adapter_configuration': format_configuration, 'format_adapter_pins': format_pins,
            'format_adapter_snapshot_sha256': snapshots, 'test_targets_read_at_lock': False,
            'references': config['references'], 'evaluation': config['evaluation'], 'uncertainty': config['uncertainty'],
            'independent_transfer_claim_allowed': False}
        put_json(output / 'evaluation_lock.json', evaluation_lock)
        _add_pin(artifact_pins, output / 'evaluation_lock.json')
        write_json(output / 'status.json', {'status': 'checking_all_references_before_metrics', 'test_targets_read': False,
            'anomaly_metrics_computed': False, 'started_utc': now()})
        verify_pins(artifact_pins)
        _verify_stable(reference_pins, reference_states)
        verify_pins(scoring_source_pins)
        verify_pins(snapshots)
        opened = True
        references = load_evaluation_references(rows, reference_rows, include_pixel_masks=False)
        # No metric module is imported or called until ALL 2010 native masks,
        # geometry, binary encodings and publisher interval labels agree.
        _verify_stable(reference_pins, reference_states)
        reference_audit = {'passed': True, 'all_reference_gates_passed': True,
            'native_frames': sum(len(r.frame_targets) for r in references.values()),
            'parents': len(references), 'mask_geometry_binary_and_interval_agreement_exact': True,
            'test_targets_read': True, 'anomaly_metrics_computed': False,
            'reference_files_unchanged': True, 'evaluation_lock_sha256': file_hash(output / 'evaluation_lock.json')}
        put_json(output / 'reference_integrity.json', reference_audit)
        _add_pin(artifact_pins, output / 'reference_integrity.json')
        if reference_audit['native_frames'] != 2010 or reference_audit['parents'] != 12:
            raise ValueError('Reference reader returned incomplete official target membership.')
        from vad.ped2_metrics import evaluate_paired_models
        metrics_started = True
        result = evaluate_paired_models(rows, predictions,
            {k: v.frame_targets for k, v in references.items()},
            bootstrap_replicates=10000, bootstrap_seed=20261020)
        metrics_completed = True
        verify_pins(artifact_pins)
        _verify_stable(reference_pins, reference_states)
        verify_pins(scoring_source_pins)
        verify_pins(snapshots)
        result.update(completed_utc=now(), status='completed',
            experiment='locked_exploratory_source_transfer_not_independent_footage_proof',
            annotation_adapter='literal_cell_struct_append_v2_representation_only',
            format_configuration=format_configuration,
            format_protocol_sha256=file_hash(args.format_protocol),
            format_configuration_sha256=file_hash(args.format_config),
            independent_transfer_claim_allowed=False, reference_integrity=reference_audit,
            prediction_registry_sha256=evaluation_lock['prediction_registry_sha256'],
            evaluation_lock_sha256=file_hash(output / 'evaluation_lock.json'),
            reference_integrity_sha256=file_hash(output / 'reference_integrity.json'),
            all_sources_inputs_checkpoints_predictions_references_unchanged=True,
            elapsed_seconds=time.monotonic() - started)
        put_json(output / 'results.json', result)
        write_json(output / 'status.json', {'status': 'completed', 'test_targets_read': True,
            'anomaly_metrics_computed': True, 'finished_utc': now(), 'results_sha256': file_hash(output / 'results.json')})
        return result
    except Exception as error:
        write_json(output / 'status.json', {'status': 'failed', 'error': f'{type(error).__name__}: {error}',
            'test_targets_read': opened, 'anomaly_metrics_started': metrics_started,
            'anomaly_metrics_completed': metrics_completed,
            'anomaly_metrics_computed': metrics_started, 'finished_utc': now()})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference-directory', type=Path, required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    parser.add_argument('--format-protocol', type=Path, required=True)
    parser.add_argument('--format-config', type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_scoring(args)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
