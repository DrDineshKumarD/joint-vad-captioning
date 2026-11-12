"""Small CPU checks for held-out caption reporting and its failure behavior."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader as CPUDataLoader

from vad.caption_evaluation import (TestCaptionReferenceDataset,
                                    _loss_statistics, evaluate_caption_references)
from vad.tokenizer import WordTokenizer


class CaptionEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = WordTokenizer(["<pad>", "<bos>", "<eos>", "<unk>", "person", "."])
        self.refs = [{"annotation_id": "test:0", "sample_id": "sample_test",
                      "video_path": "/unused/video.mp4", "caption": "Person.",
                      "start_seconds": 1.5, "end_seconds": 8.5, "split": "test",
                      "eligible_for_active_caption_manifest": True,
                      "validation_flags": [], "exclusion_reasons": [],
                      "annotation_use": "evaluation_reference_only"}]

    def test_loss_masks_pad_and_counts_eos(self):
        logits = torch.zeros(1, 3, 6)
        total, count = _loss_statistics(logits, torch.tensor([[4, 2, 0]]), 0)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(total, 2 * math.log(6), places=6)

    def test_refuses_train_and_timing_flagged_references(self):
        for changed in ({"split": "train"}, {"validation_flags": ["timing"]},
                        {"eligible_for_active_caption_manifest": False}):
            with self.assertRaises(ValueError):
                TestCaptionReferenceDataset([{**self.refs[0], **changed}], self.tokenizer, {})

    def test_evaluation_saves_generation_and_preserves_parameters(self):
        class Model(torch.nn.Module):
            max_caption_tokens = 8

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(2.0))

            def encode(self, video):
                return {"video": video}

            def caption_logits(self, encoded, inputs, attention_mask):
                return self.weight * torch.zeros(*inputs.shape, 6)

            def generate(self, encoded, max_tokens):
                return {"token_ids": torch.tensor([[4, 5, 2]])}

        model = Model()
        original = model.weight.detach().clone()

        def local_loader(dataset, **kwargs):
            return CPUDataLoader(dataset, batch_size=1, num_workers=0)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.jsonl"
            with patch("vad.caption_evaluation.DataLoader", side_effect=local_loader), \
                 patch("vad.caption_evaluation.decode_segment", return_value={"video": torch.zeros(3, 2, 4, 4)}) as decode:
                result = evaluate_caption_references(model, self.tokenizer, self.refs,
                    {"frames": 2, "size": 4, "max_caption_length": 8}, "cpu", None, path)
            decode.assert_called_once_with("/unused/video.mp4", 1.5, 8.5, 2, (4, 4))
            row = json.loads(path.read_text())
            self.assertEqual(row["generated_greedy_caption"], "person.")
            self.assertEqual(result["teacher_forced_target_tokens"], 3)
            self.assertAlmostEqual(result["caption_teacher_forced_ce"], math.log(6), places=6)
            self.assertEqual(result["protocol"], "reference_interval_oracle_captioning")
            torch.testing.assert_close(model.weight, original)
            self.assertIsNone(model.weight.grad)

    def test_decode_failure_removes_partial_output(self):
        class Model(torch.nn.Module):
            max_caption_tokens = 8

        def local_loader(dataset, **kwargs):
            return CPUDataLoader(dataset, batch_size=1, num_workers=0)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.jsonl"
            with patch("vad.caption_evaluation.DataLoader", side_effect=local_loader), \
                 patch("vad.caption_evaluation.decode_segment", side_effect=RuntimeError("bad media")):
                with self.assertRaisesRegex(RuntimeError, "bad media"):
                    evaluate_caption_references(Model(), self.tokenizer, self.refs,
                        {"max_caption_length": 8}, "cpu", None, path)
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
