"""CPU-only adapter checks using generated images; no dataset annotations opened."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from vad.data import _resize_and_center_crop
from vad.frame_data import (
    FrameSequenceDataset, index_files, numeric_frame_index, window_start_indices,
)


class FrameDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="vad-frame-inputs-")
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def make_record(self, name="sequence", count=5, width=12, height=8, value=40):
        directory = self.root / name
        directory.mkdir()
        paths = []
        for index in range(1, count + 1):
            path = directory / f"{index:03d}.tif"
            Image.fromarray(np.full((height, width), value + index, dtype=np.uint8)).save(path)
            paths.append(str(path))
        return {
            "sample_id": name, "frame_paths": paths, "frame_indices": list(range(1, count + 1)),
            "frame_count": count, "width": width, "height": height, "source_split": "train",
        }

    def dataset(self, records, window=4, stride=2, size=6):
        return FrameSequenceDataset(records, {"size": size, "frames": window}, window, stride)

    def test_numeric_image_and_mask_filename_styles_share_frame_index(self):
        self.assertEqual(numeric_frame_index("001.tif"), 1)
        self.assertEqual(numeric_frame_index("frame001.bmp"), 1)
        self.assertEqual(numeric_frame_index("FRAME021.BMP"), 21)
        self.assertEqual(numeric_frame_index("000123.JPG"), 123)
        for name in ("._001.tif", ".001.tif", ".DS_Store", "0.tif", "000.tif",
                     "clip01.tif", "frame.tif", "001.txt", "1.2.tif", "-1.png"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                numeric_frame_index(name)

    def test_index_files_numeric_sort_and_metadata_filter(self):
        directory = self.root / "frames"
        directory.mkdir()
        for index in (10, 2, 1, 5, 4, 3, 9, 8, 7, 6):
            (directory / f"{index}.tif").touch()
        for name in ("._1.tif", ".DS_Store", "notes.txt", "frame001.bmp"):
            (directory / name).touch()
        paths = index_files(directory, [".tif"])
        self.assertEqual([numeric_frame_index(path) for path in paths], list(range(1, 11)))
        self.assertTrue(all(path.is_absolute() for path in paths))

    def test_index_files_rejects_duplicates_gaps_and_bad_visible_names(self):
        for case, names in {
            "duplicates": ["001.tif", "frame001.tif"],
            "gap": ["001.tif", "003.tif"],
            "start_two": ["002.tif"],
            "bad_name": ["001.tif", "junk.tif"],
            "empty": [],
        }.items():
            with self.subTest(case=case):
                directory = self.root / case
                directory.mkdir()
                for name in names:
                    (directory / name).touch()
                with self.assertRaises(ValueError):
                    index_files(directory, [".tif"])
        with self.assertRaises(ValueError):
            index_files(self.root, ".tif")
        with self.assertRaises(ValueError):
            index_files(self.root, [".txt"])

    def test_windows_cover_every_frame_and_anchor_tail_without_duplicate_starts(self):
        self.assertEqual(window_start_indices(35, 16, 8), [1, 9, 17, 20])
        self.assertEqual(window_start_indices(32, 16, 8), [1, 9, 17])
        for width in (1, 4, 7, 16):
            for stride in range(1, width + 1):
                for count in range(1, 52):
                    starts = window_start_indices(count, width, stride)
                    self.assertEqual(starts, sorted(set(starts)))
                    covered = {i for start in starts for i in range(start, min(start + width, count + 1))}
                    self.assertEqual(covered, set(range(1, count + 1)))
                    self.assertEqual(starts[-1], max(1, count - width + 1))
        for args in ((0, 4, 2), (5, 0, 1), (5, 4, 0), (5, 4, 5), (True, 4, 2)):
            with self.assertRaises(ValueError):
                window_start_indices(*args)

    def test_windows_never_cross_sequence_boundaries(self):
        first = self.make_record("first", 7, value=20)
        second = self.make_record("second", 6, value=90)
        dataset = self.dataset([first, second])
        self.assertEqual(len(dataset), 5)
        outputs = [dataset[index] for index in range(len(dataset))]
        self.assertEqual([row["sample_id"] for row in outputs], ["first"] * 3 + ["second"] * 2)
        self.assertEqual([(row["clip_start_frame"], row["clip_end_frame"]) for row in outputs],
                         [(1, 4), (3, 6), (4, 7), (1, 4), (3, 6)])
        for row in outputs:
            base = 20 if row["sample_id"] == "first" else 90
            expected = (row["original_frame_indices"].float() + base) / 255
            torch.testing.assert_close(row["video"][0, :, 0, 0], expected)
            self.assertTrue(row["valid_frame_mask"].all())
            self.assertFalse(row["repeated_frame_mask"].any())
            self.assertFalse(any("second" in key or "time" in key for key in row))

    def test_short_clip_repeats_last_frame_and_exposes_invalid_padding(self):
        record = self.make_record(count=2)
        row = self.dataset([record], window=5, stride=3)[0]
        self.assertEqual(tuple(row["video"].shape), (3, 5, 6, 6))
        self.assertEqual(row["video"].dtype, torch.float32)
        self.assertEqual(row["original_frame_indices"].tolist(), [1, 2, 2, 2, 2])
        self.assertEqual(row["valid_frame_mask"].tolist(), [True, True, False, False, False])
        self.assertEqual(row["repeated_frame_mask"].tolist(), [False, False, True, True, True])
        self.assertEqual((row["clip_start_frame"], row["clip_end_frame"]), (1, 2))
        self.assertEqual(row["source_split"], "train")
        for channel in (1, 2):
            torch.testing.assert_close(row["video"][0], row["video"][channel])
        for frame in (2, 3, 4):
            torch.testing.assert_close(row["video"][:, 1], row["video"][:, frame])

    def test_rgb_geometry_matches_existing_video_preprocessing_without_source_changes(self):
        record = self.make_record(count=1, width=15, height=7)
        path = Path(record["frame_paths"][0])
        rgb = np.stack(np.meshgrid(np.arange(15), np.arange(7)), axis=-1).astype(np.uint8)
        rgb = np.concatenate((rgb * 10, np.full((7, 15, 1), 200, dtype=np.uint8)), axis=-1)
        Image.fromarray(rgb).save(path)
        before = path.read_bytes()
        row = self.dataset([record], window=1, stride=1, size=[5, 9])[0]
        expected = _resize_and_center_crop(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255, (5, 9))
        torch.testing.assert_close(row["video"][:, 0], expected, rtol=0, atol=0)
        self.assertEqual(tuple(row["video"].shape), (3, 1, 5, 9))
        self.assertEqual(path.read_bytes(), before)

    def test_reference_and_label_fields_are_rejected_before_decode(self):
        record = self.make_record()
        for field in ("binary_label", "caption", "ground_truth", "mask_paths", "references",
                      "annotation_path", "start_seconds", "test_labels", "unknown"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "target-free record"):
                self.dataset([{**record, field: "must not reach decoder"}])

    def test_record_schema_rejects_wrong_indices_relative_paths_and_mixed_directories(self):
        record = self.make_record(count=3)
        mutations = [
            {"frame_count": 4}, {"frame_indices": [0, 1, 2]}, {"frame_indices": [True, 2, 3]},
            {"frame_paths": list(reversed(record["frame_paths"]))}, {"width": 0},
            {"frame_paths": [Path(p).name for p in record["frame_paths"]]},
            {"source_split": "training_references"}, {"sample_id": " "},
        ]
        other = self.make_record("other", count=3)
        mutations.append({"frame_paths": [record["frame_paths"][0], other["frame_paths"][1], record["frame_paths"][2]]})
        for change in mutations:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.dataset([{**record, **change}])
        with self.assertRaises(ValueError):
            self.dataset([{key: value for key, value in record.items() if key != "height"}])
        with self.assertRaises(ValueError):
            self.dataset([record, record])
        with self.assertRaises(ValueError):
            self.dataset([record, {**record, "sample_id": "alias"}])

    def test_corrupt_frame_and_geometry_mismatch_fail_explicitly(self):
        record = self.make_record(count=5)
        dataset = self.dataset([record])
        Path(record["frame_paths"][4]).write_bytes(b"corrupt image")
        dataset[0]  # First window remains decodable; corruption is in the tail.
        with self.assertRaisesRegex(RuntimeError, "frame 5"):
            dataset[1]
        another = self.make_record("wrong_geometry", count=1)
        Image.fromarray(np.zeros((9, 12), dtype=np.uint8)).save(another["frame_paths"][0])
        with self.assertRaisesRegex(RuntimeError, "dimensions"):
            self.dataset([another])[0]

    def test_records_copied_and_unknown_fps_never_generates_seconds(self):
        record = self.make_record(count=2)
        before = copy.deepcopy(record)
        dataset = FrameSequenceDataset([record], {"frame_size": 6, "clip_seconds": 2, "clip_fps": 8}, 4, 2)
        record["frame_paths"].clear()
        record["frame_indices"].clear()
        row = dataset[0]
        self.assertEqual(row["original_frame_indices"].tolist(), [1, 2, 2, 2])
        self.assertEqual(list(dataset.records[0]["frame_paths"]), [Path(p) for p in before["frame_paths"]])
        self.assertFalse(any("time" in key or "seconds" in key or "fps" in key for key in row))
        with self.assertRaises(ValueError):
            FrameSequenceDataset([before], {"size": 6, "frames": 8}, 4, 2)


if __name__ == "__main__":
    unittest.main()
