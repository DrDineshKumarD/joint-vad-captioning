"""CPU regression tests for caption grounding and negative-pair isolation."""
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from vad.grounding import caption_nll, mismatch_caption_loss, negative_video_indices


class RecordingCaptionModel(nn.Module):
    """Small differentiable decoder that records every conditioning tensor."""
    def __init__(self):
        super().__init__()
        self.output = nn.Linear(3, 6, bias=False)
        self.calls = []
        with torch.no_grad():
            self.output.weight.copy_(torch.tensor([
                [.1, .2, -.3], [.3, -.1, .4], [-.2, .4, .1],
                [.4, .1, -.2], [-.3, .2, .4], [.2, -.4, .3],
            ]))

    def caption_logits(self, encoded, inputs, attention_mask=None):
        self.calls.append((encoded, inputs.detach().clone(), attention_mask.detach().clone()))
        # Both memory and pooled context are used, so permuting only one cannot
        # accidentally pass the gradient and consistency tests below.
        context = encoded['memory'].mean(dim=1) + encoded['pooled_visual']
        return self.output(context).unsqueeze(1).expand(-1, inputs.shape[1], -1)


class GroundingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.inputs = torch.tensor([[1, 4, 0], [1, 5, 4]])
        self.targets = torch.tensor([[4, 2, 0], [5, 4, 2]])
        self.memory = torch.tensor([
            [[.2, -.1, .4], [.1, .3, -.2]],
            [[-.3, .2, .1], [.4, -.2, .3]],
        ], requires_grad=True)
        self.pooled = torch.tensor([[.3, -.2, .1], [-.1, .4, .2]], requires_grad=True)
        self.encoded = {
            'memory': self.memory, 'pooled_visual': self.pooled,
            'features': self.memory.unsqueeze(1),
            'feature_volume': self.memory.transpose(1, 2),
            'nonbatch_tensor': torch.tensor(7., requires_grad=True),
            'metadata': 'preserved',
        }

    def test_caption_nll_uses_per_example_nonpad_mean_and_float32(self):
        logits = torch.tensor([
            [[0., 1., 2.], [2., 1., 0.]],
            [[1., 0., 2.], [1., 2., 0.]],
        ], dtype=torch.bfloat16, requires_grad=True)
        targets = torch.tensor([[2, 0], [2, 1]])
        value = caption_nll(logits, targets, pad_id=0)
        expected = torch.stack([
            F.cross_entropy(logits[0, :1].float(), targets[0, :1]),
            F.cross_entropy(logits[1].float(), targets[1]),
        ])
        self.assertEqual(value.dtype, torch.float32)
        self.assertTrue(torch.allclose(value, expected))
        value.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.equal(logits.grad[0, 1], torch.zeros(3, dtype=torch.bfloat16)))

    def test_caption_nll_all_padding_and_empty_length_are_finite_zero(self):
        for length in (0, 3):
            logits = torch.randn(2, length, 6, requires_grad=True)
            result = caption_nll(logits, torch.zeros(2, length, dtype=torch.long), 0)
            self.assertTrue(torch.equal(result, torch.zeros(2)))
            result.sum().backward()
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_negative_pair_requires_distinct_video_and_caption(self):
        tokens = torch.tensor([[1, 4, 2], [1, 5, 2], [1, 4, 2], [1, 6, 2]])
        indices, valid = negative_video_indices(['a', 'a', 'b', 'c'], tokens)
        self.assertEqual(indices.tolist(), [3, 2, 3, 0])
        self.assertEqual(valid.tolist(), [True] * 4)
        self.assertEqual(indices.dtype, torch.long)
        self.assertEqual(valid.dtype, torch.bool)
        self.assertEqual(indices.device, tokens.device)
        repeated = negative_video_indices(['a', 'a', 'b', 'c'], tokens)
        self.assertTrue(torch.equal(indices, repeated[0]))

    def test_no_valid_negative_for_one_video_or_identical_captions(self):
        for ids, tokens in [
            (['a'], torch.tensor([[1, 4, 2]])),
            (['a', 'a'], torch.tensor([[1, 4, 2], [1, 5, 2]])),
            (['a', 'b'], torch.tensor([[1, 4, 2], [1, 4, 2]])),
        ]:
            indices, valid = negative_video_indices(ids, tokens)
            self.assertEqual(indices.tolist(), list(range(len(ids))))
            self.assertFalse(valid.any())

    def test_all_encoded_tensor_keys_follow_negative_indices_and_detach(self):
        model = RecordingCaptionModel()
        loss, values = mismatch_caption_loss(
            model, self.encoded, self.inputs, self.targets, ['a', 'b'], 0, margin=10.)
        wrong, observed_inputs, mask = model.calls[1]
        for key in ('memory', 'pooled_visual', 'features', 'feature_volume'):
            self.assertTrue(torch.equal(wrong[key], self.encoded[key].detach().flip(0)))
            self.assertFalse(wrong[key].requires_grad)
        self.assertFalse(wrong['nonbatch_tensor'].requires_grad)
        self.assertEqual(wrong['metadata'], 'preserved')
        self.assertTrue(torch.equal(observed_inputs, self.inputs))
        self.assertTrue(torch.equal(mask, self.inputs.ne(0)))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(values['grounding_valid_pairs'], 2)
        self.assertTrue(all(isinstance(v, (int, float)) for v in values.values()))

    def test_correct_encoder_gradients_retained_wrong_encoder_detached_decoder_trainable(self):
        model = RecordingCaptionModel()
        correct_logits = model.caption_logits(self.encoded, self.inputs, self.inputs.ne(0))
        correct = caption_nll(correct_logits, self.targets, 0)
        expected_memory, expected_pooled = torch.autograd.grad(
            correct.mean(), (self.memory, self.pooled), retain_graph=True)
        loss, _ = mismatch_caption_loss(
            model, self.encoded, self.inputs, self.targets, ['a', 'b'], 0,
            margin=10., correct_logits=correct_logits)
        # A large margin keeps both hinges active. Encoder gradients must equal
        # positive CE alone; an adversarial negative gradient would change them.
        self.assertEqual(len(model.calls), 2)
        loss.backward()
        self.assertTrue(torch.allclose(self.memory.grad, expected_memory, atol=1e-7))
        self.assertTrue(torch.allclose(self.pooled.grad, expected_pooled, atol=1e-7))
        self.assertGreater(float(model.output.weight.grad.abs().sum()), 0.)
        wrong_memory = model.calls[1][0]['memory']
        self.assertIsNone(wrong_memory.grad_fn)

    def test_hinge_matches_per_caption_margin(self):
        model = RecordingCaptionModel()
        loss, values = mismatch_caption_loss(
            model, self.encoded, self.inputs, self.targets, ['a', 'b'], 0, margin=.2)
        correct_encoded = model.calls[0][0]
        wrong_encoded = model.calls[1][0]
        correct = caption_nll(model.caption_logits(correct_encoded, self.inputs, self.inputs.ne(0)), self.targets, 0)
        wrong = caption_nll(model.caption_logits(wrong_encoded, self.inputs, self.inputs.ne(0)), self.targets, 0)
        expected = F.relu(.2 + correct - wrong).mean()
        self.assertTrue(torch.allclose(loss, expected))
        self.assertAlmostEqual(values['grounding_loss'], float(expected.detach()), places=6)

    def test_invalid_rows_are_excluded_from_loss_and_correct_encoder_gradient(self):
        model = RecordingCaptionModel()
        inputs = torch.tensor([[1, 4], [1, 5], [1, 4]])
        targets = torch.tensor([[4, 2], [5, 2], [4, 2]])
        memory = torch.tensor([[[.1, .2, .3]], [[.2, .1, .4]], [[.4, .3, .2]]], requires_grad=True)
        pooled = memory[:, 0] * .5
        encoded = {'memory': memory, 'pooled_visual': pooled}
        loss, values = mismatch_caption_loss(model, encoded, inputs, targets,
                                              ['a', 'a', 'b'], 0, margin=10.)
        self.assertEqual(values['grounding_valid_pairs'], 2)
        loss.backward()
        # Row zero cannot use another interval from video a or the identical
        # caption from b; it contributes neither positive nor negative gradient.
        self.assertTrue(torch.equal(memory.grad[0], torch.zeros_like(memory.grad[0])))
        self.assertGreater(float(memory.grad[1:].abs().sum()), 0.)

    def test_single_batch_skips_negative_decoder_pass_with_differentiable_zero(self):
        model = RecordingCaptionModel()
        encoded = {key: value[:1] if isinstance(value, torch.Tensor) and value.ndim else value
                   for key, value in self.encoded.items()}
        loss, values = mismatch_caption_loss(
            model, encoded, self.inputs[:1], self.targets[:1], ['a'], 0)
        self.assertEqual(float(loss.detach()), 0.)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(values['grounding_valid_pairs'], 0)
        self.assertEqual(len(model.calls), 1)
        loss.backward()
        self.assertTrue(torch.equal(self.memory.grad, torch.zeros_like(self.memory)))
        self.assertTrue(torch.equal(model.output.weight.grad, torch.zeros_like(model.output.weight)))

    def test_invalid_dimensions_and_margin_raise_clear_errors(self):
        with self.assertRaises(ValueError):
            caption_nll(torch.zeros(2, 3, 6), torch.zeros(2, 4, dtype=torch.long), 0)
        with self.assertRaises(ValueError):
            negative_video_indices(['a'], self.targets)
        with self.assertRaises(ValueError):
            mismatch_caption_loss(RecordingCaptionModel(), self.encoded, self.inputs,
                                  self.targets, ['a', 'b'], 0, margin=-.1)


if __name__ == '__main__':
    unittest.main()
