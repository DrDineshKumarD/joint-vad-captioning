"""Synthetic full-field and locked-validation checks; no study data is opened."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.check_ped2_locked_validation import (
    EXPECTED_INFERENCE, EXPECTED_SPATIAL, EXPECTED_TEMPORAL, EXPECTED_VALIDATION,
    audit_locked_config, check_model, validate_locked_config,
)
from vad.frame_data import FrameSequenceDataset
from vad.ped2_frame_data import Ped2FullFieldDataset, letterbox_geometry, resize_and_letterbox
from vad.utils import file_hash


class FullFieldTests(unittest.TestCase):
    def record(self, root, count=2, width=30, height=20):
        paths = []
        for index in range(1, count + 1):
            path = root / f"{index:03d}.tif"
            Image.fromarray(np.full((height, width), (index * 40) % 256, dtype=np.uint8)).save(path)
            paths.append(str(path))
        return {"sample_id": "normal", "frame_paths": paths,
                "frame_indices": list(range(1, count + 1)), "frame_count": count,
                "width": width, "height": height, "source_split": "val"}

    def test_geometry_rounding_and_odd_padding_are_explicit(self):
        self.assertEqual(letterbox_geometry(360, 240, (224, 224)), ((149, 224), (0, 0, 37, 38)))
        self.assertEqual(letterbox_geometry(240, 360, (224, 224)), ((224, 149), (37, 38, 0, 0)))
        self.assertEqual(letterbox_geometry(4, 1, (7, 10)), ((3, 10), (0, 0, 2, 2)))
        self.assertEqual(letterbox_geometry(1000, 1, (4, 4)), ((1, 4), (0, 0, 1, 2)))
        for value in ((True, 2, (4, 4)), (2, 0, (4, 4)), (2, 2, (4, False))):
            with self.assertRaises(ValueError):
                letterbox_geometry(*value)

    def test_all_four_peripheral_markers_survive_in_landscape_and_portrait(self):
        for height, width in ((60, 120), (120, 60)):
            pixels = torch.zeros(3, height, width)
            pixels[:, :12, :12] = torch.tensor([1., 0., 0.])[:, None, None]
            pixels[:, :12, -12:] = torch.tensor([0., 1., 0.])[:, None, None]
            pixels[:, -12:, :12] = torch.tensor([0., 0., 1.])[:, None, None]
            pixels[:, -12:, -12:] = 1.
            result = resize_and_letterbox(pixels, (40, 40))
            (rh, rw), (left, right, top, bottom) = letterbox_geometry(width, height, (40, 40))
            torch.testing.assert_close(result[:, top, left], torch.tensor([1., 0., 0.]))
            torch.testing.assert_close(result[:, top, left+rw-1], torch.tensor([0., 1., 0.]))
            torch.testing.assert_close(result[:, top+rh-1, left], torch.tensor([0., 0., 1.]))
            torch.testing.assert_close(result[:, top+rh-1, left+rw-1], torch.ones(3))
            if top:
                self.assertEqual(result[:, :top].count_nonzero(), 0)
                self.assertEqual(result[:, -bottom:].count_nonzero(), 0)
            if left:
                self.assertEqual(result[:, :, :left].count_nonzero(), 0)
                self.assertEqual(result[:, :, -right:].count_nonzero(), 0)

    def test_temporal_indices_padding_and_source_files_match_original_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            record = self.record(Path(directory))
            before = {path: file_hash(path) for path in record["frame_paths"]}
            old = FrameSequenceDataset([record], {"frames": 5, "size": 12}, 5, 3)[0]
            new = Ped2FullFieldDataset([record], {"frames": 5, "size": 12}, 5, 3)[0]
            self.assertEqual(set(old), set(new))
            for name in old:
                if name == "video":
                    continue
                if isinstance(old[name], torch.Tensor):
                    torch.testing.assert_close(old[name], new[name], rtol=0, atol=0)
                else:
                    self.assertEqual(old[name], new[name])
            self.assertEqual(new["original_frame_indices"].tolist(), [1, 2, 2, 2, 2])
            self.assertEqual(tuple(new["video"].shape), (3, 5, 12, 12))
            self.assertEqual(new["video"].dtype, torch.float32)
            for index in range(2, 5):
                torch.testing.assert_close(new["video"][:, 1], new["video"][:, index], rtol=0, atol=0)
            self.assertEqual(before, {path: file_hash(path) for path in before})

    def test_anchor_tail_and_all_frame_coverage_match_original_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            record = self.record(Path(directory), count=35, width=3, height=2)
            old = FrameSequenceDataset([record], {"size": 8}, 16, 8)
            new = Ped2FullFieldDataset([record], {"size": 8}, 16, 8)
            self.assertEqual(new._windows, old._windows)
            self.assertEqual(new._windows, [(0, 1), (0, 9), (0, 17), (0, 20)])
            indices = set()
            for index in range(len(new)):
                row = new[index]
                self.assertTrue(row["valid_frame_mask"].all())
                indices.update(row["original_frame_indices"].tolist())
            self.assertEqual(indices, set(range(1, 36)))

    def test_rejects_labels_corrupt_pixels_and_geometry_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            record = self.record(Path(directory), count=1)
            with self.assertRaisesRegex(ValueError, "target-free"):
                Ped2FullFieldDataset([{**record, "mask_paths": ["forbidden"]}], {"size": 12})
            Image.new("L", (9, 9)).save(record["frame_paths"][0])
            with self.assertRaisesRegex(RuntimeError, "dimensions"):
                Ped2FullFieldDataset([record], {"size": 12})[0]
            Path(record["frame_paths"][0]).write_bytes(b"broken")
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                Ped2FullFieldDataset([record], {"size": 12})[0]
        for value in (torch.ones(1, 3, 3), torch.ones(3, 3, 3, dtype=torch.float64),
                      torch.full((3, 3, 3), float("nan")), torch.full((3, 3, 3), 1.01)):
            with self.assertRaises(ValueError):
                resize_and_letterbox(value, (8, 8))

    def test_real_dataset_window_sigmoid_and_float64_overlap_mean(self):
        class TinyFrozenModel:
            def encode(self, video):
                return video

            def detection(self, encoded, video):
                # Distinct window logits and reduced precision imitate the
                # source forward output; the helper must sigmoid in float32.
                logits = video.mean(dim=(1, 2, 3, 4)).mul(13).to(torch.bfloat16)
                return {"fused_logits": logits, "visual_logits": -logits}

        with tempfile.TemporaryDirectory() as directory:
            record = self.record(Path(directory), count=5)
            dataset = Ped2FullFieldDataset([record], {"frames": 3, "size": 12}, 3, 2)
            loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)
            predictions, coverage = check_model(TinyFrozenModel(), loader, [record], torch.device("cpu"), None)
            logits = torch.stack([dataset[index]["video"].mean().mul(13).to(torch.bfloat16)
                                  for index in range(len(dataset))])
            scores = logits.float().sigmoid()
            expected = [float(scores[0]), float(scores[0]),
                        (float(scores[0]) + float(scores[1])) / 2,
                        float(scores[1]), float(scores[1])]
            self.assertEqual([row["anomaly_score"] for row in predictions], expected)
            self.assertEqual([row["windows_covering_frame"] for row in predictions], [1, 1, 2, 1, 1])
            self.assertEqual(coverage["normal"]["frames"], 5)


class LockedConfigTests(unittest.TestCase):
    def config(self):
        return {"format_version": 1, "purpose": "ped2_strict_source_transfer_protocol",
                "protocol_id": "ped2-strict-transfer-20261020",
                "model_ids": [f"s{seed}-{variant}" for seed in (42, 43, 44) for variant in "BD"],
                "spatial": copy.deepcopy(EXPECTED_SPATIAL), "temporal": copy.deepcopy(EXPECTED_TEMPORAL),
                "inference": copy.deepcopy(EXPECTED_INFERENCE), "validation": copy.deepcopy(EXPECTED_VALIDATION),
                "package": "/fixture/package", "source_study_manifest": "/fixture/manifest.json",
                "source_study_status": "/fixture/status.json"}

    def test_locked_model_matrix_transform_temporal_and_execution_settings(self):
        original = self.config()
        self.assertEqual(validate_locked_config(original), original)
        for section, name, value in (("spatial", "policy", "center_crop"),
                                      ("spatial", "antialias", False),
                                      ("temporal", "stride_frames", 16),
                                      ("inference", "device", "cpu"),
                                      ("validation", "frames", 481)):
            config = self.config()
            config[section][name] = value
            with self.subTest(section=section, name=name), self.assertRaises(ValueError):
                validate_locked_config(config)
        config = self.config()
        config["model_ids"] = config["model_ids"][:2]
        with self.assertRaises(ValueError):
            validate_locked_config(config)

    def test_protocol_and_configuration_are_pinned_before_execution(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            config_path, protocol_path = Path(directory) / "config.json", Path(directory) / "protocol.txt"
            config_path.write_text(json.dumps(self.config()))
            protocol_path.write_text("Fixed final protocol.\n")
            _, pins = audit_locked_config(config_path, protocol_path)
            self.assertEqual(pins, {str(path): file_hash(path) for path in (config_path, protocol_path)})
            protocol_path.write_text(" ")
            with self.assertRaises(ValueError):
                audit_locked_config(config_path, protocol_path)


if __name__ == "__main__":
    unittest.main()
