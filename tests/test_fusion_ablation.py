"""CPU contract checks for matched fusion masks and the bounded pilot runner."""
from __future__ import annotations

import copy
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from vad.ablation_model import FusionAblationModel, checked_fusion_mask
from vad.model import JointVADModel


class TinyPatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv3d(3, 8, kernel_size=2, stride=2)

    def forward(self, video):
        return self.projection(video).permute(0, 2, 3, 4, 1)


class TinyVideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_features = 8
        self.patch_embed = TinyPatchEmbed()
        self.pos_drop = nn.Dropout(.1)
        self.features = nn.ModuleList([nn.Sequential(nn.Linear(8, 8), nn.GELU())])
        self.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 2)
        self.avgpool = nn.Identity()


def configuration(mask=None):
    result = {'decoder_dim': 8, 'decoder_heads': 2, 'decoder_layers': 1,
              'decoder_ffn': 16, 'dropout': .1, 'max_caption_tokens': 8,
              'semantic_steps': 2, 'semantic_enabled': True, 'reconstruction_size': 4,
              'reconstruction_hidden_dim': 8, 'activation_checkpointing': False,
              'language_embedding_std': .02, 'normalize_caption_input': True,
              'visual_prefix_scale': 1.}
    if mask is not None:
        result['fusion_mask'] = mask
    return result


def make_model(model_class=FusionAblationModel, mask=None):
    with patch('vad.model.swin3d_t', side_effect=lambda weights=None: TinyVideoEncoder()):
        return model_class(configuration(mask), 12)


class FusionAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_default_full_matches_base_state_outputs_gradients_and_rng(self):
        torch.manual_seed(31)
        baseline = make_model(JointVADModel)
        full = make_model()
        full.load_state_dict(baseline.state_dict(), strict=True)
        self.assertEqual(list(full.state_dict()), list(baseline.state_dict()))
        self.assertEqual(sum(p.numel() for p in full.parameters()), sum(p.numel() for p in baseline.parameters()))
        baseline.train()
        full.train()
        memory = torch.randn(2, 3, 8)
        encoded = {'memory': memory, 'pooled_visual': memory.mean(dim=1)}
        error = torch.tensor([.1, .2], requires_grad=True)
        rng = torch.get_rng_state()
        expected = baseline._detection_from_reconstruction(encoded, {'error': error})
        expected_rng = torch.get_rng_state()
        expected['fused_logits'].sum().backward()
        torch.set_rng_state(rng)
        actual = full._detection_from_reconstruction(encoded, {'error': error})
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            self.assertTrue(torch.equal(actual[key], expected[key]), key)
        actual['fused_logits'].sum().backward()
        for (name, before), (_, after) in zip(baseline.named_parameters(), full.named_parameters()):
            if before.grad is None:
                self.assertIsNone(after.grad, name)
            else:
                self.assertTrue(torch.equal(before.grad, after.grad), name)
        self.assertIsNone(error.grad)

    def test_all_masks_change_only_fusion_channels_and_keep_rollout(self):
        reference = make_model()
        memory = torch.randn(2, 3, 8)
        encoded = {'memory': memory, 'pooled_visual': memory.mean(dim=1)}
        error = torch.tensor([.1, .2], requires_grad=True)
        for training in (False, True):
            expected_visual = expected_semantic = None
            for semantic, reconstruction in ((True, True), (False, True), (True, False), (False, False)):
                mask = {'semantic': semantic, 'reconstruction': reconstruction}
                model = make_model(mask=mask)
                model.load_state_dict(reference.state_dict(), strict=True)
                model.train(training)
                captured = []
                hook = model.fusion_classifier.register_forward_pre_hook(
                    lambda module, inputs: captured.append(inputs[0].detach().clone()))
                torch.manual_seed(123)
                with patch.object(model, '_soft_semantic_rollout', wraps=model._soft_semantic_rollout) as rollout:
                    result = model._detection_from_reconstruction(encoded, {'error': error})
                    self.assertEqual(rollout.call_count, 1)
                hook.remove()
                features = captured[0]
                self.assertEqual(features.shape[-1], 17)
                self.assertTrue(torch.equal(features[:, :8], encoded['pooled_visual']))
                self.assertTrue(torch.equal(features[:, 8:16], result['semantic_features'] if semantic
                                            else torch.zeros_like(result['semantic_features'])))
                self.assertTrue(torch.equal(features[:, -1], error.detach() if reconstruction else torch.zeros_like(error)))
                self.assertTrue(torch.equal(result['reconstruction_error'], error.detach()))
                self.assertFalse(result['reconstruction_error'].requires_grad)
                if expected_visual is None:
                    expected_visual, expected_semantic = result['visual_logits'], result['semantic_features']
                else:
                    self.assertTrue(torch.equal(result['visual_logits'], expected_visual))
                    self.assertTrue(torch.equal(result['semantic_features'], expected_semantic))

    def test_masked_detector_keeps_auxiliary_caption_and_reconstruction_gradients(self):
        model = make_model(mask={'semantic': False, 'reconstruction': False})
        model.eval()
        video = torch.rand(1, 3, 4, 8, 8)
        result = model.detection(model.encode(video), video)
        result['fused_logits'].sum().backward()
        self.assertTrue(all(p.grad is None for p in model.caption_output.parameters()))
        self.assertTrue(all(p.grad is None for p in model.reconstruction_decoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))
        model.zero_grad(set_to_none=True)
        model.caption_logits(model.encode(video), torch.tensor([[1, 4, 5]])).sum().backward()
        self.assertTrue(any(p.grad is not None for p in model.caption_output.parameters()))
        model.zero_grad(set_to_none=True)
        model.reconstruction(model.encode(video), video)['error'].mean().backward()
        self.assertTrue(any(p.grad is not None for p in model.reconstruction_decoder.parameters()))

    def test_invalid_mask_and_disabled_semantics_are_rejected(self):
        for value in ({}, {'semantic': True}, {'semantic': 1, 'reconstruction': False},
                      {'semantic': True, 'reconstruction': True, 'other': False}, [True, True]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                checked_fusion_mask(value)
        with self.assertRaises(ValueError):
            FusionAblationModel(dict(configuration(), semantic_enabled=False), 12)


class PilotRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'scripts/train_fusion_pilot.py'
        spec = importlib.util.spec_from_file_location('fusion_pilot_under_test', path)
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def config(self):
        return {'purpose': 'validation_pilot', 'model': configuration({'semantic': True, 'reconstruction': True}),
                'training': {'epochs': {'joint': 1}}, 'dataset': {}}

    def test_pilot_requires_explicit_mask_bounded_epoch_and_safe_supervision(self):
        config = self.config()
        self.runner.validate_pilot_config(config)
        for key, value in (('purpose', 'research'),):
            changed = copy.deepcopy(config)
            changed[key] = value
            with self.assertRaises(ValueError):
                self.runner.validate_pilot_config(changed)
        for section, key, value in (('model', 'semantic_enabled', False),
                                    ('dataset', 'test_references_allowed_in_training', True),
                                    ('dataset', 'caption_intervals_are_anomaly_labels', True)):
            changed = copy.deepcopy(config)
            changed[section][key] = value
            with self.assertRaises(ValueError):
                self.runner.validate_pilot_config(changed)
        for epochs in (0, 2, True):
            changed = copy.deepcopy(config)
            changed['training']['epochs']['joint'] = epochs
            with self.assertRaises(ValueError):
                self.runner.validate_pilot_config(changed)
        changed = copy.deepcopy(config)
        del changed['model']['fusion_mask']
        with self.assertRaises(ValueError):
            self.runner.validate_pilot_config(changed)
        changed['model']['fusion_mask'] = None
        with self.assertRaises(ValueError):
            self.runner.validate_pilot_config(changed)
        for invalid in ({'purpose': 'validation_pilot', 'stage': 'caption'},
                        {'purpose': 'research', 'stage': 'joint'}):
            with self.assertRaises(ValueError):
                self.runner.validate_initializer(invalid)

    def test_entry_changes_only_process_model_class_and_forwards_joint_stage(self):
        runner = self.runner
        original_class = runner.trainer.JointVADModel
        observed = []
        def fake_main(argv):
            observed.append((runner.trainer.JointVADModel, argv))
            return 0
        with patch.object(runner, 'load_config', return_value=self.config()), \
             patch.object(runner, 'load_checkpoint', return_value={'purpose': 'research', 'stage': 'caption'}), \
             patch.object(runner.trainer, 'main', side_effect=fake_main):
            result = runner.main(['--config', 'not_opened.yaml', '--init-checkpoint', 'not_opened.pt',
                                  '--run-name', 'cpu_contract', '--device', 'cpu'])
        self.assertEqual(result, 0)
        self.assertIs(observed[0][0], FusionAblationModel)
        self.assertEqual(observed[0][1][observed[0][1].index('--stage') + 1], 'joint')
        self.assertIs(runner.trainer.JointVADModel, original_class)
        with patch('sys.stderr', new=io.StringIO()), self.assertRaises(SystemExit):
            runner.main(['--config', 'x', '--init-checkpoint', 'y', '--run-name', 'z', '--stage', 'all'])


if __name__ == '__main__':
    unittest.main()
