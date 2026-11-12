"""Only generated fixtures: these tests never open real Ped2 target values."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from vad.ped2_references import (
    load_evaluation_references, parse_interval_annotations, validate_reference_mapping,
)


class Ped2ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.annotation = self.root / "synthetic.m"
        self.annotation.write_text("gt_frame{1} = [2:3];\ngt_frame{2} = [];\n")
        self.inputs, self.references = [], []
        for sample in ("Test001", "Test002"):
            input_directory, mask_directory = self.root / sample, self.root / (sample + "_gt")
            input_directory.mkdir()
            mask_directory.mkdir()
            frames, masks = [], []
            for index in range(1, 5):
                frame, mask = input_directory / f"{index:03}.tif", mask_directory / f"{index:03}.bmp"
                # Reference loading must not decode any input; existence suffices
                # here because the separately tested input adapter owns decoding.
                frame.write_text("synthetic input placeholder, never decoded")
                pixels = np.zeros((3, 5), dtype=np.uint8)
                if sample == "Test001" and index in (2, 3):
                    pixels[0, 4] = 255  # Edge pixel: never crop away target evidence.
                Image.fromarray(pixels).save(mask)
                frames.append(str(frame))
                masks.append(str(mask))
            self.inputs.append({"sample_id": sample, "source_split": "test", "frame_count": 4,
                                "frame_indices": [1, 2, 3, 4], "frame_paths": frames,
                                "width": 5, "height": 3})
            self.references.append({"sample_id": sample, "frame_indices": [1, 2, 3, 4],
                                    "mask_paths": masks, "annotation_file": str(self.annotation),
                                    "use": "synthetic evaluation fixture"})

    def change_mask(self, sample=0, index=1, pixels=None, mode=None):
        image = Image.fromarray(pixels, mode=mode) if mode else Image.fromarray(pixels)
        image.save(self.references[sample]["mask_paths"][index])

    def test_metadata_validation_reads_no_image_or_annotation_values(self):
        with patch("vad.ped2_references.Image.open", side_effect=AssertionError("pixel read")), \
                patch.object(Path, "read_text", side_effect=AssertionError("annotation read")):
            rows = validate_reference_mapping(self.inputs[::-1], self.references[::-1])
        self.assertEqual([row["sample_id"] for row in rows], ["Test001", "Test002"])
        self.assertEqual((rows[0]["width"], rows[0]["height"]), (5, 3))

    def test_native_masks_derive_any_pixel_targets_and_match_inclusive_intervals(self):
        result = load_evaluation_references(self.inputs, self.references, include_pixel_masks=True)
        one, two = result["Test001"], result["Test002"]
        np.testing.assert_array_equal(one.frame_targets, [False, True, True, False])
        self.assertEqual(one.frame_indices, (1, 2, 3, 4))
        self.assertEqual(one.pixel_masks.shape, (4, 3, 5))
        self.assertTrue(one.pixel_masks[1, 0, 4])
        self.assertEqual(one.pixel_masks.dtype, np.bool_)
        self.assertFalse(two.frame_targets.any())
        self.assertFalse(one.frame_targets.flags.writeable)
        self.assertFalse(one.pixel_masks.flags.writeable)

    def test_default_retains_only_temporal_targets(self):
        result = load_evaluation_references(self.inputs, self.references)
        self.assertIsNone(result["Test001"].pixel_masks)

    def test_frame_prefixed_numeric_mask_filenames_align_without_pixel_reads(self):
        for index, value in enumerate(self.references[1]["mask_paths"]):
            old = Path(value)
            new = old.with_name("frame" + old.name)
            old.rename(new)
            self.references[1]["mask_paths"][index] = str(new)
        with patch("vad.ped2_references.Image.open", side_effect=AssertionError("pixel read")):
            self.assertEqual(len(validate_reference_mapping(self.inputs, self.references)), 2)

    def test_zero_one_and_boolean_encodings_are_supported(self):
        for mode in ("L", "1"):
            with self.subTest(mode=mode):
                for row in self.references:
                    for index, path in enumerate(row["mask_paths"], 1):
                        pixels = np.zeros((3, 5), dtype=np.uint8)
                        if row["sample_id"] == "Test001" and index in (2, 3):
                            pixels[0, 4] = 1 if mode == "L" else 255
                        image = Image.fromarray(pixels)
                        if mode == "1":
                            image = image.convert("1")
                        image.save(path)
                actual = load_evaluation_references(self.inputs, self.references)
                np.testing.assert_array_equal(actual["Test001"].frame_targets, [0, 1, 1, 0])

    def test_palette_uses_binary_indices_without_color_thresholding(self):
        for row in self.references:
            for index, path in enumerate(row["mask_paths"], 1):
                pixels = np.zeros((3, 5), dtype=np.uint8)
                if row["sample_id"] == "Test001" and index in (2, 3):
                    pixels[0, 4] = 1
                image = Image.fromarray(pixels).convert("P")
                image.putpalette([255, 255, 255, 0, 0, 0] + [0] * 762)
                image.save(path)
        result = load_evaluation_references(self.inputs, self.references)
        np.testing.assert_array_equal(result["Test001"].frame_targets, [0, 1, 1, 0])

    def test_intermediate_grayscale_and_rgb_fail_instead_of_thresholding(self):
        for pixels in (np.full((3, 5), 2, dtype=np.uint8), np.zeros((3, 5, 3), dtype=np.uint8)):
            with self.subTest(shape=pixels.shape):
                self.change_mask(pixels=pixels)
                with self.assertRaises(ValueError):
                    load_evaluation_references(self.inputs, self.references)

    def test_positive_encoding_cannot_mix_within_or_across_masks(self):
        for position in ((0, 1), (1, 3)):
            with self.subTest(position=position):
                pixels = np.zeros((3, 5), dtype=np.uint8)
                pixels[0, 0] = 1
                self.change_mask(*position, pixels=pixels)
                with self.assertRaisesRegex(ValueError, "cannot mix"):
                    load_evaluation_references(self.inputs, self.references)
                self.change_mask(*position, pixels=np.zeros((3, 5), dtype=np.uint8))
                # Restore original 255 anomaly for the next case.
                pixels = np.zeros((3, 5), dtype=np.uint8)
                pixels[0, 4] = 255
                self.change_mask(0, 1, pixels=pixels)

    def test_geometry_or_decode_errors_stop_evaluation(self):
        self.change_mask(pixels=np.zeros((5, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "native input geometry"):
            load_evaluation_references(self.inputs, self.references)
        Path(self.references[0]["mask_paths"][1]).write_text("not an image")
        with self.assertRaisesRegex(ValueError, "Invalid mask"):
            load_evaluation_references(self.inputs, self.references)

    def test_pixel_and_interval_disagreement_stops_evaluation(self):
        self.annotation.write_text("gt_frame{1} = [1:3]; gt_frame{2} = [];")
        with self.assertRaisesRegex(ValueError, "disagree.*evaluation stopped"):
            load_evaluation_references(self.inputs, self.references)

    def test_input_split_and_reference_field_separation(self):
        for mutation in (lambda rows: rows[0].update(source_split="train"),
                         lambda rows: rows[0].update(mask_paths=["secret"]),
                         lambda rows: rows[0].update(frame_count=True)):
            rows = copy.deepcopy(self.inputs)
            mutation(rows)
            with self.assertRaises(ValueError):
                validate_reference_mapping(rows, self.references)
        rows = copy.deepcopy(self.references)
        rows[0]["binary_label"] = 1
        with self.assertRaises(ValueError):
            validate_reference_mapping(self.inputs, rows)

    def test_missing_duplicate_or_noncontiguous_sample_membership_fails(self):
        for inputs, references in ((self.inputs, self.references[:1]),
                                   (self.inputs, [self.references[0]] * 2),
                                   ([self.inputs[0]] * 2, self.references),
                                   (self.inputs[1:], self.references[1:])):
            with self.subTest(inputs=len(inputs), references=len(references)):
                with self.assertRaises(ValueError):
                    validate_reference_mapping(inputs, references)

    def test_numeric_missing_duplicate_and_reordered_mask_paths_fail(self):
        for indices, paths in (([0, 1, 2, 3], self.references[0]["mask_paths"]),
                               ([1, 2, 3, 4], self.references[0]["mask_paths"][::-1]),
                               ([1, 2, 3, 4], [self.references[0]["mask_paths"][0]] * 4),
                               ([1, 2, 3, 4], [str(self.root / "missing.bmp")] * 4)):
            rows = copy.deepcopy(self.references)
            rows[0].update(frame_indices=indices, mask_paths=paths)
            with self.assertRaises(ValueError):
                validate_reference_mapping(self.inputs, rows)

    def test_symlink_aliases_are_not_independent_masks(self):
        alias = Path(self.references[0]["mask_paths"][1])
        alias.unlink()
        alias.symlink_to(self.references[0]["mask_paths"][0])
        with self.assertRaisesRegex(ValueError, "aliases"):
            validate_reference_mapping(self.inputs, self.references)

    def test_multiple_annotation_files_fail_without_opening_them(self):
        second = self.root / "second.m"
        second.touch()
        self.references[1]["annotation_file"] = str(second)
        with self.assertRaisesRegex(ValueError, "one separate annotation"):
            validate_reference_mapping(self.inputs, self.references)


class Ped2IntervalParserTests(unittest.TestCase):
    counts = {"Test001": 6, "Test002": 4}

    def test_cell_allocation_assignments_header_comments_and_end(self):
        text = """function [gt_frame] = UCSDped2()
        % Synthetic intervals, inclusive and one-based.
        gt_frame = cell(2,1);
        gt_frame{2} = [1, 4]; % Explicit endpoints.
        gt_frame{1} = [2 : 3 5:6];
        end
        """
        labels = parse_interval_annotations(text, self.counts)
        np.testing.assert_array_equal(labels["Test001"], [0, 1, 1, 0, 1, 1])
        np.testing.assert_array_equal(labels["Test002"], [1, 0, 0, 1])
        self.assertEqual(labels["Test001"].dtype, np.bool_)

    def test_row_cell_allocation_and_literal_cell_array(self):
        for text in ("gt_frame=cell(1,2); gt_frame{1}=[1:6]; gt_frame{2}=[];",
                     "gt_frame = { [1:6]; [] };",
                     "gt_frame = { [1:6], [] }; end"):
            with self.subTest(text=text):
                labels = parse_interval_annotations(text, self.counts)
                self.assertTrue(labels["Test001"].all())
                self.assertFalse(labels["Test002"].any())

    def test_missing_duplicate_extra_and_bad_allocation_fail(self):
        for text in ("gt_frame{1}=[1];", "gt_frame{1}=[]; gt_frame{1}=[]; gt_frame{2}=[];",
                     "gt_frame{1}=[]; gt_frame{2}=[]; gt_frame{3}=[];",
                     "gt_frame=cell(3,1);gt_frame{1}=[];gt_frame{2}=[];",
                     "gt_frame={ [] };", ""):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_interval_annotations(text, self.counts)

    def test_out_of_bounds_reversed_overlap_and_unordered_intervals_fail(self):
        for expression in ("[0:2]", "[1:7]", "[4:2]", "[1:3 3:4]", "[5 2]", "[1.5]", "[-1]", "[true]"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                parse_interval_annotations(f"gt_frame{{1}}={expression};gt_frame{{2}}=[];", self.counts)

    def test_expressions_calls_variables_and_unsupported_code_are_never_executed(self):
        for text in ("gt_frame{1}=[1:2:5];gt_frame{2}=[];",
                     "gt_frame{1}=[1+1];gt_frame{2}=[];",
                     "gt_frame{1}=[1:end];gt_frame{2}=[];",
                     "gt_frame{1}=ones(1,6);gt_frame{2}=[];",
                     "system('touch /tmp/ped2-test-should-never-exist');gt_frame{1}=[];gt_frame{2}=[];",
                     "import os;gt_frame{1}=[];gt_frame{2}=[];",
                     "gt_frame{1}=[];gt_frame{2}=[];\x00"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_interval_annotations(text, self.counts)


if __name__ == "__main__":
    unittest.main()
