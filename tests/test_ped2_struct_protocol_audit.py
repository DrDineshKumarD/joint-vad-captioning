"""Independent append-struct format tests; only generated target fixtures."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from vad.ped2_reference_struct_adapter import load_evaluation_references, parse_interval_annotations
from vad.ped2_references import (
    load_evaluation_references as original_reference_loader,
    parse_interval_annotations as original_interval_parser,
)


class Ped2AppendStructureAuditTests(unittest.TestCase):
    counts = {"Test001": 6, "Test002": 4}
    flat = "gt_frame{1}=[2:3 6];gt_frame{2}=[1,4];"
    structured = ("TestVideoFile={};\n"
                  "TestVideoFile{end+1}.gt_frame=[2:3 6];\n"
                  "TestVideoFile{end+1}.gt_frame=[1,4];\n")

    def test_append_order_is_canonical_and_labels_match_original_parser_exactly(self):
        parsed = parse_interval_annotations(self.structured, self.counts)
        expected = original_interval_parser(self.flat, self.counts)
        self.assertEqual(list(parsed), ["Test001", "Test002"])
        for sample in self.counts:
            np.testing.assert_array_equal(parsed[sample], expected[sample])

    def test_comments_whitespace_empty_and_singleton_entries_preserve_semantics(self):
        parsed = parse_interval_annotations(
            "% Synthetic representation only.\nTestVideoFile = { };\n"
            "TestVideoFile { end + 1 } . gt_frame = [ ]; % nothing anomalous\n"
            "TestVideoFile{end+1}.gt_frame = [ 1 : 2, 4 ];\n", self.counts)
        np.testing.assert_array_equal(parsed["Test001"], [0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(parsed["Test002"], [1, 1, 0, 1])

    def test_exact_initializer_and_complete_append_count_are_required(self):
        for text in (
            "", "TestVideoFile={};", self.structured.split("\n", 1)[1],
            "TestVideoFile={};TestVideoFile={};" + self.structured,
            "TestVideoFile={};TestVideoFile{end+1}.gt_frame=[];",
            self.structured + "TestVideoFile{end+1}.gt_frame=[];",
            self.structured + "TestVideoFile={};",
            self.structured.replace("TestVideoFile={};", "TestVideoFile=cell(1,2);"),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_interval_annotations(text, self.counts)

    def test_other_fields_indexes_structures_and_mixed_representations_fail(self):
        for altered in (
            self.structured.replace("end+1", "end", 1),
            self.structured.replace("end+1", "end+2", 1),
            self.structured.replace("end+1", "1", 1),
            self.structured.replace(".gt_frame", ".another_field", 1),
            self.structured.replace(".gt_frame", ".gt_frame{1}", 1),
            self.structured.replace("TestVideoFile", "OtherVideoFile", 1),
            self.structured + "gt_frame{1}=[];",
            "function [TestVideoFile,gt_frame]=UCSDped2\n" + self.structured,
        ):
            with self.subTest(altered=altered), self.assertRaises(ValueError):
                parse_interval_annotations(altered, self.counts)

    def test_interval_boundary_arithmetic_overlap_and_step_rules_stay_unchanged(self):
        for expression in ("[0:3]", "[1:7]", "[4:2]", "[2:3 3:4]", "[6 2]", "[1:2:5]",
                           "[1+1]", "[1:end]", "[1.5]", "[-1]", "[true]", "ones(1,3)"):
            text = f"TestVideoFile={{}};TestVideoFile{{end+1}}.gt_frame={expression};TestVideoFile{{end+1}}.gt_frame=[];"
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                parse_interval_annotations(text, self.counts)

    def test_executable_tokens_and_unrecognized_statements_are_never_accepted(self):
        for inserted in ("system('anything');", "eval('anything');", "import os;", "x=1;", "clear all;", "\x00"):
            with self.subTest(inserted=inserted), self.assertRaises(ValueError):
                parse_interval_annotations(self.structured + inserted, self.counts)


class Ped2AppendReferenceAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.annotation = self.root / "synthetic.m"
        self.inputs, self.references = [], []
        for sample in ("Test001", "Test002"):
            original, masks = self.root / sample, self.root / (sample + "_gt")
            original.mkdir(); masks.mkdir()
            frame_paths, mask_paths = [], []
            for index in range(1, 5):
                path, target = original / f"{index:03}.tif", masks / f"{index:03}.bmp"
                path.write_text("unused input placeholder; reference reader never decodes inputs")
                array = np.zeros((3, 5), dtype=np.uint8)
                if sample == "Test001" and index in (2, 3):
                    array[0, 4] = 255
                Image.fromarray(array).save(target)
                frame_paths.append(str(path)); mask_paths.append(str(target))
            self.inputs.append({"sample_id": sample, "source_split": "test", "frame_count": 4,
                                "frame_indices": [1, 2, 3, 4], "frame_paths": frame_paths, "width": 5, "height": 3})
            self.references.append({"sample_id": sample, "frame_indices": [1, 2, 3, 4], "mask_paths": mask_paths,
                                    "annotation_file": str(self.annotation)})
        self.structured = "TestVideoFile={};TestVideoFile{end+1}.gt_frame=[2:3];TestVideoFile{end+1}.gt_frame=[];"
        self.annotation.write_text(self.structured)

    def test_native_mask_results_match_original_reference_loader_exactly(self):
        self.annotation.write_text("gt_frame{1}=[2:3];gt_frame{2}=[];")
        original = original_reference_loader(self.inputs, self.references, include_pixel_masks=True)
        self.annotation.write_text(self.structured)
        adapted = load_evaluation_references(self.inputs, self.references, include_pixel_masks=True)
        for sample in original:
            a, b = original[sample], adapted[sample]
            self.assertEqual((a.sample_id, a.frame_indices, a.native_width, a.native_height),
                             (b.sample_id, b.frame_indices, b.native_width, b.native_height))
            np.testing.assert_array_equal(a.frame_targets, b.frame_targets)
            np.testing.assert_array_equal(a.pixel_masks, b.pixel_masks)
            self.assertFalse(b.frame_targets.flags.writeable)
            self.assertFalse(b.pixel_masks.flags.writeable)
        self.assertTrue(adapted["Test001"].pixel_masks[1, 0, 4])

    def test_mask_interval_disagreement_never_selects_an_alternate_target_source(self):
        self.annotation.write_text(self.structured.replace("[2:3]", "[1:3]"))
        with self.assertRaisesRegex(ValueError, "disagree"):
            load_evaluation_references(self.inputs, self.references)

    def test_nonbinary_geometry_and_mixed_positive_encodings_still_fail(self):
        path = self.references[1]["mask_paths"][0]
        for array in (np.ones((3, 5), dtype=np.uint8), np.zeros((5, 3), dtype=np.uint8),
                      np.full((3, 5), 5, dtype=np.uint8)):
            with self.subTest(shape=array.shape, value=int(array.max())):
                Image.fromarray(array).save(path)
                with self.assertRaises(ValueError):
                    load_evaluation_references(self.inputs, self.references)


if __name__ == "__main__":
    unittest.main()
