"""Synthetic Ped1 reference contracts; no real annotation or mask values read."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from vad import ped1_native
from vad import ped1_references as reference
from vad.ped1_metrics import TEST_IDS


def literal(entries=None):
    entries = ["[141:144]"] * 36 if entries is None else entries
    return "TestVideoFile={};\n" + "\n".join(
        f"TestVideoFile{{end+1}}.gt_frame={entry};" for entry in entries)


class Ped1LiteralParserTests(unittest.TestCase):
    counts = {identifier: 200 for identifier in TEST_IDS}

    def test_ordered_literal_ranges_cover_all36_and_keep142_native(self):
        text = "% fixture only\n" + literal(["[1:2 141:144 200]"] + ["[]"] * 35)
        labels = reference.parse_interval_annotations(text, self.counts)
        self.assertEqual(list(labels), list(TEST_IDS))
        self.assertEqual(np.flatnonzero(labels["Test001"]).tolist(), [0, 1, 140, 141, 142, 143, 199])
        self.assertFalse(labels["Test017"].any())

    def test_missing_extra_or_noncanonical_counts_fail(self):
        for text in (literal(["[]"] * 35), literal(["[]"] * 37)):
            with self.assertRaises(ValueError):
                reference.parse_interval_annotations(text, self.counts)
        for counts in ({**self.counts, "Test001": 199}, {**self.counts, "Test001": True},
                       {key: value for key, value in self.counts.items() if key != "Test001"}):
            with self.assertRaises(ValueError):
                reference.parse_interval_annotations(literal(), counts)

    def test_overlap_out_of_bounds_and_executable_syntax_fail_without_fallback(self):
        for expression in ("[140:145 144:148]", "[2 2]", "[3:1]", "[0:2]", "[199:201]",
                           "[1:2:5]", "[1+1]", "[x]", "[1.5]", "[NaN]"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                reference.parse_interval_annotations(literal([expression] + ["[]"] * 35), self.counts)
        for text in ("system('touch BAD');" + literal(), literal() + "disp(1);",
                     literal().replace("end+1", "1", 1), "gt_frame={" + "[];" * 36 + "};",
                     literal() + "\x00"):
            with self.subTest(text=text[:60]), self.assertRaises(ValueError):
                reference.parse_interval_annotations(text, self.counts)


class Ped1ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.failure_bytes = b"synthetic pinned unreadable TIFF"
        cls.failure_sha = hashlib.sha256(cls.failure_bytes).hexdigest()
        cls.records = []
        for identifier in TEST_IDS:
            directory = cls.root / "Test" / identifier
            directory.mkdir(parents=True)
            paths = []
            for index in range(1, 201):
                path = directory / f"{index:03d}.tif"
                path.write_bytes(cls.failure_bytes if (identifier, index) == ("Test017", 142) else b"input metadata only")
                paths.append(str(path))
            observed = [True] * 200
            sources = list(range(1, 201))
            if identifier == "Test017":
                observed[141], sources[141] = False, 141
            cls.records.append({"sample_id": identifier, "frame_count": 200, "width": 238, "height": 158,
                "source_split": "test", "frame_paths": paths, "frame_indices": list(range(1, 201)),
                "input_frame_indices": sources, "input_observed_frame_mask": observed,
                "endpoint_frame_mask": observed.copy()})
        cls.annotation = cls.root / "Test" / "UCSDped1.m"
        cls.annotation.write_text(literal(), encoding="utf-8")
        for identifier in reference.MASK_PARENT_IDS:
            directory = cls.root / "Test" / (identifier + "_gt")
            directory.mkdir()
            for index in range(1, 201):
                pixels = np.zeros((158, 238), dtype=np.bool_)
                pixels[0, 0] = 141 <= index <= 144
                Image.fromarray(pixels).save(directory / f"{index:03d}.bmp")
        cls.rows = ped1_native.reference_paths_metadata(cls.root, cls.records)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.patches = [mock.patch.object(ped1_native, "KNOWN_FAILURE_SHA256", self.failure_sha),
                        mock.patch.object(ped1_native, "KNOWN_FAILURE_BYTES", len(self.failure_bytes))]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()

    def test_metadata_validation_opens_no_annotation_or_mask_value(self):
        real_open = Image.open
        def input_only_open(path, *args, **kwargs):
            if Path(path).suffix.lower() in (".bmp", ".m"):
                raise AssertionError("Reference values must remain unopened")
            return real_open(path, *args, **kwargs)
        with mock.patch.object(Path, "read_text", side_effect=AssertionError("No annotation text")), \
             mock.patch.object(Image, "open", side_effect=input_only_open):
            rows = reference.validate_reference_mapping(self.records, self.rows)
        self.assertEqual(len(rows), 36)
        self.assertEqual(sum(row["pixel_reference_available"] for row in rows), 10)
        self.assertEqual(sum(len(row["mask_paths"]) for row in rows), 2000)
        self.assertEqual(rows[16]["frame_indices"][141:143], (142, 143))

    def test_gate_rejects_before_metadata_or_file_reads(self):
        for gate in (False, None, 1, "yes"):
            with mock.patch.object(reference, "validate_reference_mapping", side_effect=AssertionError("Must not inspect")):
                with self.assertRaisesRegex(ValueError, "remain sealed"):
                    reference.load_evaluation_references([], [], predictions_sealed=gate)

    def test_ten_masks_exactly_agree_and_other26_keep_temporal_targets_without_invented_masks(self):
        results = reference.load_evaluation_references(self.records, self.rows,
            predictions_sealed=True, include_pixel_masks=True)
        self.assertEqual(len(results), 36)
        self.assertEqual(sum(value.pixel_masks is not None for value in results.values()), 10)
        self.assertEqual(results["Test003"].pixel_masks.shape, (200, 158, 238))
        self.assertIsNone(results["Test017"].pixel_masks)
        self.assertTrue(results["Test017"].frame_targets[141])
        self.assertEqual(results["Test017"].frame_indices[141:143], (142, 143))
        self.assertFalse(results["Test017"].frame_targets.flags.writeable)
        self.assertFalse(results["Test003"].pixel_masks.flags.writeable)

    def test_wrong_missing_extra_coverage_and_native_metadata_fail(self):
        changes = []
        bad = copy.deepcopy(self.rows); bad[2]["pixel_reference_paths"].pop(); changes.append(bad)
        bad = copy.deepcopy(self.rows); bad[0]["pixel_reference_paths"] = [self.rows[2]["pixel_reference_paths"][0]]; changes.append(bad)
        bad = copy.deepcopy(self.rows); bad[2]["pixel_reference_filename_coverage_available"] = False; changes.append(bad)
        bad = copy.deepcopy(self.rows); bad[0]["frame_indices"][141] = 141; changes.append(bad)
        bad = copy.deepcopy(self.rows); bad[0]["temporal_annotation_source_stat"]["bytes"] += 1; changes.append(bad)
        bad = copy.deepcopy(self.rows); bad[0]["reference_file_contents_read"] = True; changes.append(bad)
        for bad in changes:
            with self.assertRaises(ValueError):
                reference.validate_reference_mapping(self.records, bad)
        for key, value in (("width", 239), ("frame_count", 199), ("source_split", "val")):
            bad = copy.deepcopy(self.records); bad[0][key] = value
            with self.assertRaises(ValueError):
                reference.validate_reference_mapping(bad, self.rows)

    def test_mapping_checks_known_corrupt_identity_with_existing_loader(self):
        path = Path(self.records[16]["frame_paths"][141])
        path.write_bytes(b"changed")
        try:
            with self.assertRaisesRegex(ValueError, "SHA256/size changed"):
                reference.validate_reference_mapping(self.records, self.rows)
        finally:
            path.write_bytes(self.failure_bytes)

    def test_native_mask_geometry_encoding_and_temporal_disagreement_stop_without_fallback(self):
        path = Path(next(row for row in self.rows if row["sample_id"] == "Test003")["pixel_reference_paths"][140])
        saved = path.read_bytes()
        variants = [np.zeros((158, 238), dtype=np.bool_), np.ones((157, 238), dtype=np.bool_),
                    np.full((158, 238), 2, dtype=np.uint8), np.full((158, 238), 255, dtype=np.uint8),
                    np.zeros((158, 238, 3), dtype=np.uint8)]
        try:
            for pixels in variants:
                Image.fromarray(pixels).save(path)
                with self.subTest(shape=pixels.shape, value=pixels.flat[0]), self.assertRaises(ValueError):
                    reference.load_evaluation_references(self.records, self.rows, predictions_sealed=True)
                path.write_bytes(saved)
        finally:
            path.write_bytes(saved)

    def test_mask_hardlink_alias_is_rejected_before_pixels(self):
        import os
        path = Path(self.rows[2]["pixel_reference_paths"][1])
        saved = path.read_bytes()
        path.unlink()
        os.link(self.rows[2]["pixel_reference_paths"][0], path)
        try:
            with self.assertRaisesRegex(ValueError, "alias"):
                reference.validate_reference_mapping(self.records, self.rows)
        finally:
            path.unlink()
            path.write_bytes(saved)

    def test_added_mask_filename_or_unexpected_temporal_only_directory_fails_closed(self):
        extra = self.root / "Test" / "Test003_gt" / "201.bmp"
        extra.write_bytes(b"undeclared mask must not be decoded")
        try:
            with self.assertRaisesRegex(ValueError, "filename membership"):
                reference.validate_reference_mapping(self.records, self.rows)
        finally:
            extra.unlink()
        unexpected = self.root / "Test" / "Test001_gt"
        unexpected.mkdir()
        try:
            with self.assertRaisesRegex(ValueError, "Unexpected mask directory"):
                reference.validate_reference_mapping(self.records, self.rows)
        finally:
            unexpected.rmdir()


if __name__ == "__main__":
    unittest.main()
