#!/usr/bin/env python3
"""Fixed ten-epoch, three-seed fusion study with strict recovery safeguards.

The unchanged trainer is given FusionAblationModel only inside this process.
Every resulting checkpoint is marked fusion_study so generic research evaluators
cannot silently evaluate its weights with an unmasked base model.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import vad.train as trainer
from vad.ablation_model import FusionAblationModel, checked_fusion_mask
from vad.utils import file_hash, fingerprint, load_checkpoint, load_config

REFERENCE_CONFIG = Path(os.environ.get('JVC_REFERENCE_CONFIG', ROOT / 'configs/train_v2.yaml'))
SPLIT_ROOT = Path(os.environ.get('JVC_SPLIT_ROOT', ROOT / 'data/ucf_aligned_v1'))
STUDY_SEEDS = (42, 43, 44)
EXECUTION_LIMITS = {'max_optimizer_windows_per_epoch': None, 'max_validation_batches': None}
OPERATIONAL_TRAINING_FIELDS = {'device', 'num_workers', 'prefetch_factor', 'print_every_updates'}


def check_no_caps(config):
    caps = config.get('training', {}).get('steps_per_epoch', {})
    if not isinstance(caps, dict) or any(value is not None for value in caps.values()):
        raise ValueError('Training steps_per_epoch caps are prohibited in the full fusion study.')
    limits = config.get('execution_limits', {})
    if (not isinstance(limits, dict) or not set(limits) <= set(EXECUTION_LIMITS)
            or any(value is not None for value in limits.values())):
        raise ValueError('Training or validation execution caps are prohibited in the full fusion study.')


def architecture(config):
    result = copy.deepcopy(config.get('model', {}))
    # Initializer weights supply every tensor; the constructor cannot download a
    # second encoder. These two settings do not change the model architecture.
    result.pop('weights', None)
    result.pop('fusion_mask', None)
    return result


def validate_study_config(config, reference=None):
    if config.get('purpose') != 'fusion_study':
        raise ValueError('This runner requires purpose=fusion_study.')
    if type(config.get('seed')) is not int or config['seed'] not in STUDY_SEEDS:
        raise ValueError('The fixed study seeds are 42, 43 and 44.')
    model = config.get('model', {})
    if model.get('semantic_enabled') is not True:
        raise ValueError('Every variant must retain semantic_enabled=true.')
    if not isinstance(model.get('fusion_mask'), dict):
        raise ValueError('An explicit two-boolean fusion_mask is required.')
    checked_fusion_mask(model['fusion_mask'])
    epochs = config.get('training', {}).get('epochs', {})
    expected_epochs = {'reconstruction': 1, 'caption': 8, 'joint': 10}
    if (epochs != expected_epochs or any(type(value) is not int for value in epochs.values())):
        raise ValueError('The study requires reconstruction/caption/joint epochs of 1/8/10.')
    check_no_caps(config)
    dataset = config.get('dataset', {})
    if dataset.get('test_references_allowed_in_training') is not False:
        raise ValueError('Test references must remain explicitly disabled.')
    if dataset.get('caption_intervals_are_anomaly_labels') is not False:
        raise ValueError('Caption intervals must not be treated as anomaly labels.')
    if Path(dataset.get('split_root', '')).resolve() != SPLIT_ROOT.resolve():
        raise ValueError('Use the frozen ucf_aligned_v1 split package.')
    protocol = config.get('experiment_protocol')
    if not isinstance(protocol, str) or not protocol or not Path(protocol).is_absolute():
        raise ValueError('An absolute frozen experiment_protocol path is required.')
    reference = load_config(REFERENCE_CONFIG) if reference is None else reference
    if architecture(config) != architecture(reference):
        raise ValueError('Model architecture and semantic formulation must match the frozen V2 reference.')
    for section in ('dataset', 'video', 'tokenizer', 'grounding', 'loss_weights', 'validation', 'inference'):
        if config.get(section) != reference.get(section):
            raise ValueError('Scientific settings changed from the fixed reference: ' + section)
    training = {key: value for key, value in config['training'].items() if key not in OPERATIONAL_TRAINING_FIELDS}
    expected_training = {key: value for key, value in reference['training'].items()
                         if key not in OPERATIONAL_TRAINING_FIELDS}
    if training != expected_training:
        raise ValueError('Training hyperparameters must match the fixed study reference.')


def validate_initializer(checkpoint, config):
    if checkpoint.get('purpose') != 'research' or checkpoint.get('stage') != 'caption':
        raise ValueError('A reviewed research caption-stage initializer is required; pilot/joint checkpoints are prohibited.')
    parent = checkpoint.get('config', {})
    if type(parent.get('seed')) is not int or parent['seed'] != config['seed']:
        raise ValueError('The caption initializer seed must match the joint-training seed.')
    if checkpoint.get('config_sha256') != fingerprint(parent):
        raise ValueError('Initializer configuration fingerprint is inconsistent.')
    if architecture(parent) != architecture(config):
        raise ValueError('Initializer and study model architectures differ.')
    if Path(parent.get('dataset', {}).get('split_root', '')).resolve() != SPLIT_ROOT.resolve():
        raise ValueError('Initializer uses a different dataset protocol.')
    check_no_caps(parent)
    # The unchanged trainer additionally verifies the actual package hash,
    # training-only vocabulary and strict state-dict compatibility.


def validate_resume(checkpoint, config):
    if checkpoint.get('purpose') != 'fusion_study' or checkpoint.get('stage') != 'joint':
        raise ValueError('Resume requires a fusion_study joint-stage checkpoint.')
    epoch = checkpoint.get('epoch_completed')
    if (type(epoch) is not int or not 1 <= epoch <= 10
            or checkpoint.get('completed_stages', {}).get('joint') != epoch):
        raise ValueError('Resume requires a completed joint epoch between 1 and 10.')
    expected = copy.deepcopy(config)
    expected['execution_limits'] = dict(EXECUTION_LIMITS)
    if (checkpoint.get('config') != expected
            or checkpoint.get('config_sha256') != fingerprint(expected)):
        raise ValueError('Resume configuration, seed and fusion mask must exactly match the saved study.')
    check_no_caps(checkpoint['config'])


def validate_resume_boundary(path, checkpoint, config):
    path = Path(path).resolve()
    if path.name != 'last.pt' or path.parent.name != 'checkpoints':
        raise ValueError('Recover only from this run\'s checkpoints/last.pt, not a selected earlier epoch.')
    run = path.parent.parent
    epoch = checkpoint['epoch_completed']
    history_path = run / 'history.jsonl'
    history = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
    if ([row.get('stage') for row in history] != ['joint'] * epoch
            or [row.get('epoch') for row in history] != list(range(1, epoch + 1))
            or history[-1].get('global_step') != checkpoint.get('global_step')):
        raise ValueError('Checkpoint/history epoch boundary is incomplete; reconcile the run before resuming.')
    if any(not (run / 'validation' / f'joint_epoch_{number:03d}.json').is_file()
           for number in range(1, epoch + 1)):
        raise ValueError('A completed validation record is missing; reconcile the run before resuming.')
    if not (run / 'checkpoints/best_joint.pt').is_file():
        raise ValueError('The run\'s selected joint checkpoint is missing.')
    archived_protocol = run / 'experiment_protocol.txt'
    if (not archived_protocol.is_file()
            or file_hash(archived_protocol) != file_hash(config['experiment_protocol'])):
        raise ValueError('The active experiment protocol differs from the archived run protocol.')
    # Exact split, source snapshots, vocabulary and RNG/optimizer restoration
    # remain enforced by trainer.main after these recovery checks.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--stage', choices=('joint',), default='joint')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--init-checkpoint', type=Path)
    mode.add_argument('--resume', type=Path)
    parser.add_argument('--run-name')
    parser.add_argument('--device', choices=('cuda', 'cpu'))
    args = parser.parse_args(argv)
    if args.resume and args.run_name:
        parser.error('--run-name is only valid for a new initialized run')
    if not args.resume and not args.run_name:
        parser.error('--run-name is required for a new initialized run')
    config = load_config(args.config)
    validate_study_config(config)
    if not Path(config['experiment_protocol']).is_file():
        raise ValueError('The frozen experiment protocol file is missing.')
    checkpoint = load_checkpoint(args.resume or args.init_checkpoint)
    if args.resume:
        validate_resume(checkpoint, config)
        validate_resume_boundary(args.resume, checkpoint, config)
    else:
        validate_initializer(checkpoint, config)
    del checkpoint
    forwarded = ['--config', str(args.config), '--stage', 'joint']
    if args.resume:
        forwarded += ['--resume', str(args.resume)]
    else:
        forwarded += ['--init-checkpoint', str(args.init_checkpoint), '--run-name', args.run_name]
    if args.device:
        forwarded += ['--device', args.device]
    original_class = trainer.JointVADModel
    try:
        trainer.JointVADModel = FusionAblationModel
        return trainer.main(forwarded)
    finally:
        trainer.JointVADModel = original_class


if __name__ == '__main__':
    raise SystemExit(main())
