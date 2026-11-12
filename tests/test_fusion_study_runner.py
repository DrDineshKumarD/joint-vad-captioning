"""CPU-only contract checks for the fixed multi-seed fusion-study entry point."""
from __future__ import annotations

import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vad.ablation_model import FusionAblationModel
from vad.utils import fingerprint, load_config

PATH = Path(__file__).resolve().parents[1] / 'scripts/train_fusion_study.py'
SPEC = importlib.util.spec_from_file_location('fusion_study_under_test', PATH)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class FusionStudyRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = load_config(runner.REFERENCE_CONFIG)
        cls.reference['experiment_protocol'] = str(Path(__file__).resolve().parents[1] / 'docs/experiment_protocol.md')

    def config(self, seed=42):
        value = copy.deepcopy(self.reference)
        value.update(purpose='fusion_study', seed=seed)
        value['model']['fusion_mask'] = {'semantic': True, 'reconstruction': True}
        return value

    def initializer(self, seed=42):
        config = copy.deepcopy(self.reference)
        config['seed'] = seed
        config['execution_limits'] = dict(runner.EXECUTION_LIMITS)
        return {'purpose': 'research', 'stage': 'caption', 'config': config,
                'config_sha256': fingerprint(config)}

    def resumed(self, config=None, epoch=2):
        config = self.config() if config is None else copy.deepcopy(config)
        config['execution_limits'] = dict(runner.EXECUTION_LIMITS)
        return {'purpose': 'fusion_study', 'stage': 'joint', 'config': config,
                'config_sha256': fingerprint(config), 'epoch_completed': epoch,
                'completed_stages': {'joint': epoch}, 'global_step': 320}

    def test_accepts_three_seeds_four_masks_and_operational_changes(self):
        for seed in (42, 43, 44):
            for semantic in (False, True):
                for reconstruction in (False, True):
                    config = self.config(seed)
                    config['model']['fusion_mask'] = {'semantic': semantic, 'reconstruction': reconstruction}
                    config['training'].update(device='cpu', num_workers=0, prefetch_factor=1, print_every_updates=5)
                    runner.validate_study_config(config, self.reference)
                    runner.validate_initializer(self.initializer(seed), config)

    def test_rejects_wrong_purpose_seed_architecture_and_unsafe_supervision(self):
        for key, value in (('purpose', 'research'), ('seed', 41), ('seed', True)):
            config = self.config()
            config[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                runner.validate_study_config(config, self.reference)
        changes = [('model', 'semantic_enabled', False), ('model', 'decoder_dim', 128),
                   ('model', 'fusion_mask', None), ('dataset', 'test_references_allowed_in_training', True),
                   ('dataset', 'caption_intervals_are_anomaly_labels', True),
                   ('dataset', 'split_root', '/different/protocol'), ('video', 'bag_clips', 4),
                   ('validation', 'max_false_positive_rate', .2)]
        for section, key, value in changes:
            config = self.config()
            config[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                runner.validate_study_config(config, self.reference)

    def test_rejects_epoch_caps_and_changed_training_settings(self):
        for epoch in (0, 1, 9, 11, True):
            config = self.config()
            config['training']['epochs']['joint'] = epoch
            with self.subTest(epoch=epoch), self.assertRaises(ValueError):
                runner.validate_study_config(config, self.reference)
        config = self.config()
        config['training']['steps_per_epoch']['joint'] = 10
        with self.assertRaisesRegex(ValueError, 'caps'):
            runner.validate_study_config(config, self.reference)
        for key in runner.EXECUTION_LIMITS:
            config = self.config()
            config['execution_limits'] = {key: 1}
            with self.assertRaisesRegex(ValueError, 'caps'):
                runner.validate_study_config(config, self.reference)
        config = self.config()
        config['training']['learning_rates']['joint'] = .001
        with self.assertRaisesRegex(ValueError, 'hyperparameters'):
            runner.validate_study_config(config, self.reference)

    def test_initializer_rejects_seed_stage_pilot_and_partial_parent(self):
        with self.assertRaisesRegex(ValueError, 'seed'):
            runner.validate_initializer(self.initializer(43), self.config(42))
        for key, value in (('stage', 'joint'), ('purpose', 'validation_pilot'), ('purpose', 'fusion_study')):
            checkpoint = self.initializer()
            checkpoint[key] = value
            with self.assertRaises(ValueError):
                runner.validate_initializer(checkpoint, self.config())
        checkpoint = self.initializer()
        checkpoint['config']['execution_limits']['max_validation_batches'] = 2
        checkpoint['config_sha256'] = fingerprint(checkpoint['config'])
        with self.assertRaisesRegex(ValueError, 'caps'):
            runner.validate_initializer(checkpoint, self.config())

    def test_resume_requires_exact_seed_mask_config_and_completed_epoch(self):
        runner.validate_resume(self.resumed(), self.config())
        for key, value in (('purpose', 'research'), ('stage', 'caption'), ('epoch_completed', 11),
                           ('epoch_completed', 0), ('epoch_completed', True)):
            checkpoint = self.resumed()
            checkpoint[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                runner.validate_resume(checkpoint, self.config())
        for mutate in ('seed', 'mask', 'caps'):
            checkpoint = self.resumed()
            if mutate == 'seed':
                checkpoint['config']['seed'] = 43
            elif mutate == 'mask':
                checkpoint['config']['model']['fusion_mask']['semantic'] = False
            else:
                checkpoint['config']['execution_limits']['max_optimizer_windows_per_epoch'] = 1
            checkpoint['config_sha256'] = fingerprint(checkpoint['config'])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                runner.validate_resume(checkpoint, self.config())

    def test_resume_checks_logged_boundary_and_protocol_contents(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            run = directory / 'run'
            (run / 'checkpoints').mkdir(parents=True)
            (run / 'validation').mkdir()
            (run / 'checkpoints/best_joint.pt').touch()
            path = run / 'checkpoints/last.pt'
            protocol = directory / 'protocol.txt'
            protocol.write_text('fixed scientific protocol\n')
            (run / 'experiment_protocol.txt').write_bytes(protocol.read_bytes())
            config = self.config()
            config['experiment_protocol'] = str(protocol)
            checkpoint = self.resumed(config)
            history = [{'stage': 'joint', 'epoch': 1, 'global_step': 160},
                       {'stage': 'joint', 'epoch': 2, 'global_step': 320}]
            history_path = run / 'history.jsonl'
            history_path.write_text(''.join(json.dumps(row) + '\n' for row in history))
            for epoch in (1, 2):
                (run / 'validation' / f'joint_epoch_{epoch:03d}.json').write_text('{}')
            runner.validate_resume_boundary(path, checkpoint, config)
            with self.assertRaisesRegex(ValueError, 'last.pt'):
                runner.validate_resume_boundary(run / 'checkpoints/best_joint.pt', checkpoint, config)
            protocol.write_text('changed scientific protocol\n')
            with self.assertRaisesRegex(ValueError, 'protocol'):
                runner.validate_resume_boundary(path, checkpoint, config)
            protocol.write_bytes((run / 'experiment_protocol.txt').read_bytes())
            history_path.write_text(json.dumps(history[0]) + '\n')
            with self.assertRaisesRegex(ValueError, 'boundary'):
                runner.validate_resume_boundary(path, checkpoint, config)

    def test_main_injects_ablation_class_and_restores_it_for_new_and_resumed_runs(self):
        original = runner.trainer.JointVADModel
        observed = []
        def fake_main(argv):
            observed.append((runner.trainer.JointVADModel, argv))
            return 0
        with patch.object(runner, 'load_config', return_value=self.config()), \
             patch.object(runner, 'validate_study_config'), \
             patch.object(runner, 'load_checkpoint', return_value=self.initializer()), \
             patch.object(runner, 'validate_initializer') as initializer, \
             patch.object(runner.trainer, 'main', side_effect=fake_main):
            self.assertEqual(runner.main(['--config', 'not_opened', '--init-checkpoint', 'not_opened.pt',
                                          '--run-name', 'new_seed42', '--device', 'cpu']), 0)
            initializer.assert_called_once()
        self.assertIs(observed[-1][0], FusionAblationModel)
        self.assertIs(runner.trainer.JointVADModel, original)
        with patch.object(runner, 'load_config', return_value=self.config()), \
             patch.object(runner, 'validate_study_config'), \
             patch.object(runner, 'load_checkpoint', return_value=self.resumed()), \
             patch.object(runner, 'validate_resume') as resumed, \
             patch.object(runner, 'validate_resume_boundary'), \
             patch.object(runner.trainer, 'main', side_effect=fake_main):
            self.assertEqual(runner.main(['--config', 'not_opened', '--resume', 'checkpoints/last.pt']), 0)
            resumed.assert_called_once()
        self.assertIn('--resume', observed[-1][1])
        self.assertNotIn('--run-name', observed[-1][1])
        self.assertEqual(observed[-1][1][observed[-1][1].index('--stage') + 1], 'joint')
        self.assertIs(runner.trainer.JointVADModel, original)

    def test_cli_rejects_partial_limits_resume_run_name_and_wrong_stage(self):
        fresh = ['--config', 'not_opened', '--init-checkpoint', 'not_opened.pt', '--run-name', 'run']
        invalid = [fresh + ['--max-steps', '1'], fresh + ['--max-val-batches', '1'],
                   fresh + ['--stage', 'all'], fresh + ['--resume', 'last.pt'],
                   ['--config', 'x', '--resume', 'last.pt', '--run-name', 'ignored'],
                   ['--config', 'x', '--init-checkpoint', 'caption.pt']]
        for argv in invalid:
            with self.subTest(argv=argv), patch('sys.stderr', new=io.StringIO()), self.assertRaises(SystemExit):
                runner.main(argv)


if __name__ == '__main__':
    unittest.main()
