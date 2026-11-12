"""Small regression checks for the real trainer; no dataset media or GPU needed."""
from __future__ import annotations

import copy
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from vad.train import checkpoint_payload, detection_loss, train_epoch
from vad.utils import (atomic_torch_save, capture_rng, clip_bag_logits,
                       load_checkpoint, restore_rng)


class _Writer:
    def add_scalar(self, *args, **kwargs):
        pass


class TrainingCoreTests(unittest.TestCase):
    def test_mil_pools_instances_before_video_supervision(self):
        logits = torch.tensor([[1., 9., 3., -7.], [-4., -2., 0., -9.]],
                              requires_grad=True)
        pooled = clip_bag_logits(logits, 0.5)
        torch.testing.assert_close(pooled, torch.tensor([6., -1.]))
        pooled.sum().backward()
        torch.testing.assert_close(logits.grad,
            torch.tensor([[0., .5, .5, 0.], [0., .5, .5, 0.]]))

        class Detector(nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = nn.Parameter(torch.tensor([-3., -1., 4., -2.,
                                                        -4., -2., -1., -5.]))

            def encode(self, video):
                return video

            def detection(self, encoded, video):
                return {'fused_logits': self.logits, 'visual_logits': self.logits}

        model = Detector()
        batch = {'video': torch.zeros(2, 4, 3, 1, 1, 1),
                 'binary_label': torch.tensor([1., 0.])}
        config = {'training': {'mil_topk_fraction': .25},
                  'loss_weights': {'detection': 1., 'visual_detection': 0.,
                                   'temporal_smoothness': 0., 'anomaly_sparsity': 0.}}
        loss, _ = detection_loss(model, batch, torch.device('cpu'), config)
        expected = nn.functional.binary_cross_entropy_with_logits(
            torch.tensor([4., -1.]), batch['binary_label'])
        torch.testing.assert_close(loss, expected)
        loss.backward()
        # One selected instance per bag gets MIL gradient. Labeling every clip
        # with its video's label would incorrectly produce eight nonzero grads.
        self.assertEqual(model.logits.grad.count_nonzero().item(), 2)

    def test_short_accumulation_tail_receives_full_optimizer_update(self):
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        batches = [{'video': torch.ones(1, 1), 'target': torch.ones(1, 1)}
                   for _ in range(3)]

        def simple_loss(current_model, batch, device):
            loss = (current_model(batch['video']) - batch['target']).square().mean()
            return loss, {'normal_reconstruction_mse': float(loss.detach())}

        config = {'training': {'gradient_accumulation_steps': 2,
                              'max_grad_norm': 100., 'print_every_updates': 100}}
        with patch('vad.train.reconstruction_loss', side_effect=simple_loss):
            result, step = train_epoch(
                model, 'reconstruction', {'normal': batches}, optimizer, scaler,
                scheduler, config, torch.device('cpu'), None, _Writer(), 0)
        self.assertEqual((result['micro_batches'], result['optimizer_updates'], step),
                         (3, 2, 2))
        # Two identical microbatches give w=0.2; the final single microbatch
        # must give w=0.36. Dividing that tail by two would give w=0.28.
        torch.testing.assert_close(model.weight, torch.tensor([[.36]]))

    def test_boundary_checkpoint_restores_next_update_and_all_rngs(self):
        original_rng = capture_rng()
        try:
            random.seed(1307)
            np.random.seed(1307)
            torch.manual_seed(1307)
            model = nn.Sequential(nn.Linear(3, 4), nn.Dropout(.25), nn.Linear(4, 1))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.9)
            scaler = torch.amp.GradScaler('cuda', enabled=False)

            def update(current_model, current_optimizer, current_scheduler, current_scaler):
                current_model.train()
                current_optimizer.zero_grad(set_to_none=True)
                target = random.random() + float(np.random.random()) + float(torch.rand(()))
                loss = (current_model(torch.tensor([[.2, .4, .7]])) - target).square().mean()
                current_scaler.scale(loss).backward()
                current_scaler.step(current_optimizer)
                current_scaler.update()
                current_scheduler.step()

            update(model, optimizer, scheduler, scaler)
            payload = checkpoint_payload(
                model, optimizer, scaler, scheduler, {'purpose': 'unit_regression'},
                'test_split_digest', {'vocabulary': ['<pad>', '<bos>', '<eos>', 'word']},
                'reconstruction', 1, 1, -.5, {'reconstruction': 1}, {'source': 'none'})
            with tempfile.TemporaryDirectory(prefix='vad-resume-regression-') as directory:
                path = Path(directory) / 'last.pt'
                atomic_torch_save(payload, path)
                update(model, optimizer, scheduler, scaler)
                expected_model = copy.deepcopy(model.state_dict())
                expected_optimizer = copy.deepcopy(optimizer.state_dict())
                expected_scheduler = copy.deepcopy(scheduler.state_dict())
                expected_draws = (random.random(), float(np.random.random()), torch.rand(4))

                # New construction consumes RNG; restoring only model weights
                # is insufficient to reproduce the next dropout/noise update.
                resumed = nn.Sequential(nn.Linear(3, 4), nn.Dropout(.25), nn.Linear(4, 1))
                resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=.01)
                resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, 1, gamma=.9)
                resumed_scaler = torch.amp.GradScaler('cuda', enabled=False)
                loaded = load_checkpoint(path)
                resumed.load_state_dict(loaded['model'])
                resumed_optimizer.load_state_dict(loaded['optimizer'])
                resumed_scheduler.load_state_dict(loaded['scheduler'])
                resumed_scaler.load_state_dict(loaded['scaler'])
                restore_rng(loaded['rng'])
                update(resumed, resumed_optimizer, resumed_scheduler, resumed_scaler)
                for key, value in resumed.state_dict().items():
                    torch.testing.assert_close(value, expected_model[key], rtol=0, atol=0)
                self.assertEqual(resumed_scheduler.state_dict(), expected_scheduler)
                self.assertEqual(resumed_optimizer.param_groups[0]['lr'],
                                 expected_optimizer['param_groups'][0]['lr'])
                for index, values in resumed_optimizer.state_dict()['state'].items():
                    for key, value in values.items():
                        torch.testing.assert_close(value, expected_optimizer['state'][index][key],
                                                   rtol=0, atol=0)
                self.assertEqual(random.random(), expected_draws[0])
                self.assertEqual(float(np.random.random()), expected_draws[1])
                torch.testing.assert_close(torch.rand(4), expected_draws[2], rtol=0, atol=0)
        finally:
            restore_rng(original_rng)


if __name__ == '__main__':
    unittest.main()
