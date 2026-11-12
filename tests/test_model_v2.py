"""Backward compatibility and visual conditioning contracts for the v2 decoder."""
import importlib.util
from pathlib import Path
import unittest
from unittest import mock

import torch
from torch.nn import functional as F
from torchvision.models.video import swin3d_t

from vad.model import JointVADModel


OPTIONS = {
    "decoder_dim": 32, "decoder_heads": 4, "decoder_layers": 1,
    "decoder_ffn": 64, "dropout": 0, "max_caption_tokens": 12,
    "semantic_steps": 2, "reconstruction_size": 16,
    "reconstruction_hidden_dim": 32, "activation_checkpointing": False,
}
V2_OPTIONS = {
    **OPTIONS, "language_embedding_std": 0.02,
    "normalize_caption_input": True, "visual_prefix_scale": 1.0,
}


class ModelV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_disabled_options_load_legacy_state_and_match_outputs_exactly(self):
        archive = (Path(__file__).resolve().parents[1] / "runs" /
                   "ucf-uca-v1-20261014/evaluation/heldout_v1/source_snapshot/model.py")
        if not archive.is_file():
            self.skipTest("The preserved v1 source snapshot is unavailable.")
        spec = importlib.util.spec_from_file_location("preserved_v1_model", archive)
        legacy_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy_module)
        torch.manual_seed(81)
        legacy = legacy_module.JointVADModel(OPTIONS, 30).eval()
        torch.manual_seed(81)
        current = JointVADModel({**OPTIONS, "language_embedding_std": None,
                                 "normalize_caption_input": False,
                                 "visual_prefix_scale": 0}, 30).eval()
        self.assertEqual(set(current.state_dict()), set(legacy.state_dict()))
        for key, tensor in legacy.state_dict().items():
            self.assertTrue(torch.equal(current.state_dict()[key], tensor), key)
        current.load_state_dict(legacy.state_dict(), strict=True)
        self.assertIsInstance(current.caption_input_norm, torch.nn.Identity)
        memory = torch.randn(1, 4, 32)
        encoded = {"memory": memory, "pooled_visual": memory.mean(1)}
        tokens = torch.tensor([[1, 4, 5, 6]])
        with torch.no_grad():
            self.assertTrue(torch.equal(legacy.caption_logits(encoded, tokens),
                                        current.caption_logits(encoded, tokens)))
            self.assertTrue(torch.equal(legacy._soft_semantic_rollout(encoded),
                                        current._soft_semantic_rollout(encoded)))

    def test_small_language_initialization_preserves_encoder(self):
        # A supplied encoder represents an already initialized/pretrained one;
        # no network access is needed to check that its weights remain intact.
        encoder = swin3d_t(weights=None)
        with torch.no_grad():
            encoder.patch_embed.proj.weight.fill_(0.1234)
        expected = encoder.patch_embed.proj.weight.detach().clone()
        with mock.patch("vad.model.swin3d_t", return_value=encoder) as constructor:
            model = JointVADModel({**V2_OPTIONS, "weights": "kinetics400"}, 1000)
        self.assertIsNotNone(constructor.call_args.kwargs["weights"])
        self.assertTrue(torch.equal(model.encoder.patch_embed.proj.weight, expected))
        self.assertEqual(float(model.token_embedding.weight[model.pad_id].detach().abs().sum()), 0)
        self.assertAlmostEqual(float(model.token_embedding.weight[4:].detach().std()), 0.02, delta=0.001)
        self.assertAlmostEqual(float(model.caption_position_embedding.weight.detach().std()), 0.02, delta=0.003)

    def test_visual_prefix_remains_effective_without_cross_attention(self):
        model = JointVADModel(V2_OPTIONS, 30).eval()
        # Isolate the direct conditioning path from ordinary cross-attention.
        with torch.no_grad():
            for layer in model.caption_decoder.layers:
                for parameter in layer.multihead_attn.parameters():
                    parameter.zero_()
        first = torch.randn(1, 4, 32, requires_grad=True)
        second = torch.randn(1, 4, 32)
        stale_pool = torch.zeros(1, 32)
        tokens = torch.tensor([[1, 4, 5]])
        left = model.caption_logits({"memory": first, "pooled_visual": stale_pool}, tokens)
        right = model.caption_logits({"memory": second, "pooled_visual": stale_pool}, tokens)
        self.assertFalse(torch.allclose(left, right, atol=1e-6))
        left.square().mean().backward()
        self.assertIsNotNone(first.grad)
        self.assertGreater(float(first.grad.abs().sum()), 0)

    def test_caption_stage_trains_input_norm_and_preserves_causality(self):
        model = JointVADModel(V2_OPTIONS, 30).eval()
        model.set_trainable_stage("reconstruction")
        self.assertTrue(all(not p.requires_grad for p in model.caption_input_norm.parameters()))
        model.set_trainable_stage("caption", freeze_encoder=True)
        self.assertTrue(all(p.requires_grad for p in model.caption_input_norm.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))
        memory = torch.randn(1, 4, 32)
        encoded = {"memory": memory}
        left = model.caption_logits(encoded, torch.tensor([[1, 4, 5, 6]]))
        right = model.caption_logits(encoded, torch.tensor([[1, 4, 10, 11]]))
        self.assertTrue(torch.allclose(left[:, :2], right[:, :2], atol=1e-7, rtol=1e-6))
        F.cross_entropy(left.transpose(1, 2), torch.tensor([[4, 5, 6, 2]])).backward()
        gradients = [p.grad for p in model.caption_input_norm.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)

    def test_v2_reference_tokens_cannot_change_detection(self):
        model = JointVADModel(V2_OPTIONS, 30).eval()
        video = torch.rand(1, 3, 4, 32, 32)
        with torch.no_grad():
            first = model(video, torch.tensor([[1, 4, 5, 2]]))
            second = model(video, torch.tensor([[1, 10, 11, 2]]))
        self.assertTrue(torch.equal(first["fused_logits"], second["fused_logits"]))
        self.assertTrue(torch.equal(first["semantic_features"], second["semantic_features"]))
        self.assertFalse(torch.equal(first["caption_logits"], second["caption_logits"]))


if __name__ == "__main__":
    unittest.main()
