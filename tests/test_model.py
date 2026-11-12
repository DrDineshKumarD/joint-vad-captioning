"""Regression checks for target isolation, causal language decoding and gradients."""
import copy
import unittest

import torch

from vad.model import JointVADModel
from vad.predict import sliding_intervals


class ModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(19)
        cls.model=JointVADModel({'decoder_dim':32,'decoder_heads':4,'decoder_layers':1,
                                 'decoder_ffn':64,'dropout':0,'max_caption_tokens':12,
                                 'semantic_steps':2,'reconstruction_size':16,
                                 'reconstruction_hidden_dim':32,'activation_checkpointing':True},20)
        cls.video=torch.rand(1,3,4,32,32)

    def setUp(self):
        self.model.zero_grad(set_to_none=True)
        self.model.set_trainable_stage('joint')
        self.model.eval()

    def test_reference_caption_cannot_change_anomaly_score(self):
        with torch.no_grad():
            left=self.model(self.video,torch.tensor([[1,4,5,2]]))
            right=self.model(self.video,torch.tensor([[1,10,11,2]]))
        self.assertTrue(torch.equal(left['fused_logits'],right['fused_logits']))
        self.assertTrue(torch.equal(left['semantic_features'],right['semantic_features']))
        self.assertFalse(torch.equal(left['caption_logits'],right['caption_logits']))

    def test_future_tokens_cannot_change_prefix_logits(self):
        with torch.no_grad():
            encoded=self.model.encode(self.video)
            left=self.model.caption_logits(encoded,torch.tensor([[1,4,5,6]]))
            right=self.model.caption_logits(encoded,torch.tensor([[1,4,10,11]]))
        self.assertTrue(torch.allclose(left[:,:2],right[:,:2],atol=1e-7,rtol=1e-6))

    def test_detector_gradients_exclude_normal_reconstruction_decoder(self):
        self.model.train()
        result=self.model.detection(self.model.encode(self.video),self.video)
        result['fused_logits'].sum().backward()
        self.assertTrue(all(p.grad is None for p in self.model.reconstruction_decoder.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.model.caption_output.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.model.encoder.parameters()))

    def test_normal_reconstruction_has_finite_decoder_gradients(self):
        self.model.set_trainable_stage('reconstruction')
        self.model.train()
        result=self.model.reconstruction(self.model.encode(self.video),self.video)
        result['error'].mean().backward()
        gradients=[p.grad for p in self.model.reconstruction_decoder.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertTrue(all(p.grad is None for p in self.model.caption_output.parameters()))

    def test_generation_has_no_reference_tokens_and_freeze_is_respected(self):
        self.model.set_trainable_stage('caption',freeze_encoder=True)
        self.model.train()
        self.assertFalse(self.model.encoder.training)
        self.assertTrue(all(not p.requires_grad for p in self.model.encoder.parameters()))
        self.model.eval()
        with torch.no_grad():
            generated=self.model.generate(self.model.encode(self.video),max_tokens=4)
        self.assertEqual(generated['token_ids'].shape[0],1)
        self.assertTrue(generated['token_ids'].shape[1] <= 4)
        self.assertFalse((generated['token_ids']==self.model.bos_id).any())

    def test_sliding_windows_cover_short_and_long_media_without_gap(self):
        self.assertEqual(sliding_intervals(0.2,2,2),[(0.0,0.2)])
        windows=sliding_intervals(7.3,2,2)
        self.assertEqual(windows[0][0],0)
        self.assertEqual(windows[-1][1],7.3)
        self.assertTrue(all(right[0] <= left[1] for left,right in zip(windows,windows[1:])))
        with self.assertRaises(ValueError): sliding_intervals(10,2,3)


if __name__=='__main__':
    unittest.main()
