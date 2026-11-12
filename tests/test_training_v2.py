"""CPU integration contracts for v2 selection, optimization and validation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from vad.train import (accumulation_steps, caption_loss, enforce_final_joint_eligibility, optimizer_groups,
                       selection_value, validate)


class _EncoderAndHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.head = nn.Linear(4, 1)


class _CaptionModel(nn.Module):
    pad_id = 0

    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.randn(2, 3, 7))

    def encode(self, video):
        return {"memory": video}

    def caption_logits(self, encoded, inputs, attention_mask=None):
        return self.logits[:len(inputs)]


class TrainingV2Tests(unittest.TestCase):
    def test_completed_joint_resume_requires_final_caption_eligibility(self):
        config = {"validation": {"joint_caption_eligibility_required": True},
                  "training": {"epochs": {"joint": 10}}}
        with tempfile.TemporaryDirectory(prefix="vad-final-eligibility-") as directory:
            run = Path(directory)
            (run / "validation").mkdir()
            metrics_path = run / "validation/joint_epoch_007.json"
            with patch("vad.train.load_checkpoint", return_value={"epoch_completed": 7}) as load, \
                    patch("vad.train.write_json") as write:
                metrics_path.write_text(json.dumps({"caption_grounding": {"collapse_check_passed": False}}))
                with self.assertRaisesRegex(RuntimeError, "No joint checkpoint passed"):
                    enforce_final_joint_eligibility(run, config, {"joint": 10})
                self.assertFalse(write.call_args.args[1]["caption_eligible"])
                metrics_path.write_text(json.dumps({"caption_grounding": {"collapse_check_passed": True}}))
                enforce_final_joint_eligibility(run, config, {"joint": 10})
                self.assertTrue(write.call_args.args[1]["caption_eligible"])
                self.assertEqual(write.call_args.args[1]["selected_epoch"], 7)
                self.assertFalse(write.call_args.args[1]["test_evaluation_performed"])
                self.assertEqual(load.call_count, 2)

    def test_caption_selection_prioritizes_passing_grounding(self):
        failed = {"caption_teacher_forced_ce": 1.0,
                  "caption_grounding": {"collapse_check_passed": False}}
        passed = {"caption_teacher_forced_ce": 4.0,
                  "caption_grounding": {"collapse_check_passed": True}}
        self.assertGreater(selection_value("caption", passed)[0],
                           selection_value("caption", failed)[0])
        improved = {**passed, "caption_teacher_forced_ce": 3.0}
        self.assertGreater(selection_value("caption", improved)[0],
                           selection_value("caption", passed)[0])

    def test_low_false_alarm_selection_is_lexicographic(self):
        config = {"validation": {"selection": "low_false_alarm"}}
        def metric(recall, partial_auc, auc):
            return {"low_false_alarm_operating_point": {
                "recall": recall, "standardized_partial_auc": partial_auc},
                "video_roc_auc": auc}
        high_recall = selection_value("joint", metric(.6, .55, .60), config)[0]
        high_auc = selection_value("joint", metric(.5, .99, .99), config)[0]
        self.assertGreater(high_recall, high_auc)
        tie_recall = selection_value("joint", metric(.6, .56, .59), config)[0]
        self.assertGreater(tie_recall, high_recall)
        tie_both = selection_value("joint", metric(.6, .56, .61), config)[0]
        self.assertGreater(tie_both, tie_recall)

    def test_joint_selection_rejects_collapsed_captions_when_required(self):
        config = {"validation": {"selection": "low_false_alarm",
                                 "joint_caption_eligibility_required": True}}
        failed = {"low_false_alarm_operating_point": {
            "recall": 1., "standardized_partial_auc": 1.}, "video_roc_auc": 1.,
            "caption_grounding": {"collapse_check_passed": False}}
        passed = {"low_false_alarm_operating_point": {
            "recall": .1, "standardized_partial_auc": .51}, "video_roc_auc": .55,
            "caption_grounding": {"collapse_check_passed": True}}
        self.assertGreater(selection_value("joint", passed, config)[0],
                           selection_value("joint", failed, config)[0])

    def test_optimizer_groups_cover_trainable_parameters_once(self):
        model = _EncoderAndHeads()
        config = {"training": {"learning_rates": {"joint": .001},
                                "encoder_learning_rate_multiplier": .1}}
        groups = optimizer_groups(model, config, "joint")
        self.assertEqual({group["name"]: group["lr"] for group in groups},
                         {"heads": .001, "encoder": .0001})
        flattened = [id(p) for group in groups for p in group["params"]]
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(set(flattened), {id(p) for p in model.parameters()})
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(False)
        frozen = optimizer_groups(model, config, "joint")
        self.assertEqual(len(frozen), 1)
        self.assertEqual({id(p) for p in frozen[0]["params"]},
                         {id(p) for p in model.head.parameters()})

    def test_legacy_optimizer_order_and_accumulation_are_preserved(self):
        model = _EncoderAndHeads()
        config = {"training": {"learning_rates": {"caption": .001},
                                "gradient_accumulation_steps": 8}}
        groups = optimizer_groups(model, config, "caption")
        self.assertEqual(len(groups), 1)
        self.assertEqual([id(p) for p in groups[0]["params"]],
                         [id(p) for p in model.parameters()])
        self.assertEqual(accumulation_steps(config, "caption"), 8)
        config["training"]["stage_accumulation_steps"] = {"caption": 1}
        self.assertEqual(accumulation_steps(config, "caption"), 1)
        self.assertEqual(accumulation_steps(config, "joint"), 8)

    def test_validation_caption_ce_excludes_training_grounding_penalty(self):
        torch.manual_seed(17)
        model = _CaptionModel()
        tokens = torch.tensor([[1, 4, 2, 0], [1, 5, 6, 2]])
        batch = {"video": torch.zeros(2, 1), "tokens": tokens,
                 "sample_id": ["train_a", "train_b"]}
        expected = F.cross_entropy(model.logits.transpose(1, 2), tokens[:, 1:],
                                   ignore_index=0, reduction="sum") / tokens[:, 1:].ne(0).sum()
        config = {"grounding": {"loss_weight": .1, "margin": .2}}
        with patch("vad.train.mismatch_caption_loss",
                   return_value=(model.logits.sum() * 0 + 7, {"grounding_loss": 7})) as mismatch:
            train_loss, values = caption_loss(model, batch, torch.device("cpu"), 0, config)
        self.assertEqual(mismatch.call_count, 1)
        torch.testing.assert_close(train_loss, expected + .7)
        self.assertAlmostEqual(values["caption_ce"], float(expected.detach()))
        with patch("vad.train.mismatch_caption_loss",
                   side_effect=AssertionError("Training regularizer entered validation")):
            metrics = validate(model, "caption", {"caption": [batch]}, config,
                               torch.device("cpu"), None)
        self.assertAlmostEqual(metrics["caption_teacher_forced_ce"], float(expected.detach()))
        self.assertEqual(metrics["caption_examples_evaluated"], 2)


if __name__ == "__main__":
    unittest.main()
