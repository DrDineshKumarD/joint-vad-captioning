#!/usr/bin/env python3
"""One-epoch, validation-only fusion pilot using the unchanged staged trainer.

This entry point only changes the model class inside its own process. It neither
changes completed-run source files nor resets any checkpoint decoder weights.
Pilot checkpoints remain marked validation_pilot rather than research results.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import vad.train as trainer
from vad.ablation_model import FusionAblationModel, checked_fusion_mask
from vad.utils import load_checkpoint, load_config


def validate_pilot_config(config):
    if config.get('purpose') != 'validation_pilot':
        raise ValueError('This runner requires purpose=validation_pilot.')
    if config.get('model', {}).get('semantic_enabled') is not True:
        raise ValueError('Every pilot variant must retain semantic_enabled=true.')
    if not isinstance(config['model'].get('fusion_mask'), dict):
        raise ValueError('Pilot configurations must record an explicit fusion_mask.')
    checked_fusion_mask(config['model']['fusion_mask'])
    epochs = config.get('training', {}).get('epochs', {}).get('joint')
    if type(epochs) is not int or epochs != 1:
        raise ValueError('A bounded pilot requires exactly one joint epoch.')
    dataset = config.get('dataset', {})
    if dataset.get('test_references_allowed_in_training', False):
        raise ValueError('Test references are prohibited in the validation pilot.')
    if dataset.get('caption_intervals_are_anomaly_labels', False):
        raise ValueError('Caption intervals are not anomaly-interval labels.')


def validate_initializer(checkpoint):
    if checkpoint.get('purpose') != 'research' or checkpoint.get('stage') != 'caption':
        raise ValueError('Initialize every variant from the same reviewed research caption-stage checkpoint.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--stage', choices=('joint',), default='joint')
    parser.add_argument('--init-checkpoint', type=Path, required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'))
    parser.add_argument('--max-steps', type=int,
                        help='Optional short training verification; validation remains complete.')
    args = parser.parse_args(argv)
    if args.max_steps is not None and args.max_steps < 1:
        parser.error('--max-steps must be positive')
    validate_pilot_config(load_config(args.config))
    validate_initializer(load_checkpoint(args.init_checkpoint))
    forwarded = ['--config', str(args.config), '--stage', 'joint', '--init-checkpoint',
                 str(args.init_checkpoint), '--run-name', args.run_name]
    if args.device:
        forwarded += ['--device', args.device]
    if args.max_steps is not None:
        forwarded += ['--max-steps', str(args.max_steps)]
    original_class = trainer.JointVADModel
    try:
        trainer.JointVADModel = FusionAblationModel
        return trainer.main(forwarded)
    finally:
        trainer.JointVADModel = original_class


if __name__ == '__main__':
    raise SystemExit(main())
