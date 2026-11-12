"""Synthetic strict native-reference tests; no real dataset/model is read."""
from __future__ import annotations
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from vad import ucf_dense_references_20261023 as refs


class StrictReferenceTests(unittest.TestCase):
    text = "Abuse901_x264.mp4 Abuse 1 3 7 10\nNormal_Videos_999_x264.mp4 Normal -1 -1 -1 -1\n"

    def row(self, interval="1 3 -1 -1"):
        return refs.parse_annotation_text("Abuse901_x264.mp4 Abuse " + interval)["Abuse901_x264.mp4"]

    def test_six_field_literal_preservation(self):
        rows = refs.parse_annotation_text(self.text, ["Normal_Videos_999_x264.mp4", "Abuse901_x264.mp4"])
        self.assertEqual(rows["Abuse901_x264.mp4"].raw_pairs, ((1, 3), (7, 10)))
        self.assertEqual(rows["Normal_Videos_999_x264.mp4"].source_line_number, 2)
        with self.assertRaises(Exception):
            rows["Abuse901_x264.mp4"].category = "Normal"

    def test_rejects_wrong_column_count_and_noninteger_expressions(self):
        for bad in ("1 3 -1", "1 3 -1 -1 90", "1.0 3 -1 -1", "1+1 3 -1 -1", "True 3 -1 -1", "1e2 3 -1 -1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.row(bad)

    def test_rejects_empty_bom_and_nul(self):
        for text in ("", " \n", "\ufeff"+self.text, self.text+"\x00"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                refs.parse_annotation_text(text)

    def test_rejects_unknown_or_disagreeing_category_and_paths(self):
        for text in ("Abuse901_x264.mp4 Other 1 3 -1 -1", "Abuse901_x264.mp4 Arrest 1 3 -1 -1", "../Abuse901_x264.mp4 Abuse 1 3 -1 -1", "Abuse901_x264.npy Abuse 1 3 -1 -1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                refs.parse_annotation_text(text)

    def test_rejects_duplicates_and_membership_missing_extra(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            refs.parse_annotation_text(self.text+self.text)
        for expected in (["Abuse901_x264.mp4"], ["Abuse901_x264.mp4", "missing.mp4"], ["Abuse901_x264.mp4"]*2):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                refs.parse_annotation_text(self.text, expected)

    def test_rejects_mixed_negative_sentinels_reversal_and_absent_first(self):
        for bad in ("-1 4 -1 -1", "1 -1 -1 -1", "-2 -2 -1 -1", "3 1 -1 -1", "-1 -1 1 4"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.row(bad)

    def test_normal_and_anomalous_sentinel_consistency(self):
        with self.assertRaises(ValueError):
            self.row("-1 -1 -1 -1")
        with self.assertRaises(ValueError):
            refs.parse_annotation_text("Normal_Videos_999_x264.mp4 Normal 1 2 -1 -1")

    def test_zero_start_requires_explicit_author_policy(self):
        row = self.row("0 2 -1 -1")
        self.assertEqual(row.raw_pairs, ((0, 2), (-1, -1)))
        with self.assertRaises(ValueError):
            refs.project_intervals(row, 10, policy=refs.STRICT_POLICY)
        projected = refs.project_intervals(row, 10, policy=refs.AUTHOR_POLICY)
        self.assertEqual(projected["effective_intervals"], [[1, 2]])
        self.assertEqual(projected["support_adjustments"][0]["raw"], [0, 2])

    def test_endpoint_support_intersection_is_explicit_and_empty_supported(self):
        row = self.row("8 12 -1 -1")
        with self.assertRaises(ValueError):
            refs.project_intervals(row, 10, policy=refs.STRICT_POLICY)
        projected = refs.project_intervals(row, 10, policy=refs.AUTHOR_POLICY)
        self.assertEqual(projected["effective_intervals"], [[8, 10]])
        self.assertEqual(projected["support_adjustments"][0]["decoded_frames"], 10)
        self.assertIsNone(refs.project_intervals(row, 7, policy=refs.AUTHOR_POLICY)["effective_intervals"][0])
        self.assertIsNone(refs.project_intervals(self.row("0 0 -1 -1"), 7, policy=refs.AUTHOR_POLICY)["effective_intervals"][0])

    def test_invalid_count_or_implicit_policy_fails(self):
        for count in (True, 0, -1, 10.0, None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                refs.project_intervals(self.row(), count, policy=refs.AUTHOR_POLICY)
        with self.assertRaises(ValueError):
            refs.project_intervals(self.row(), 10, policy="zero_based")

    def test_overlapping_and_unordered_events_preserved_as_union(self):
        row = self.row("7 10 1 8")
        self.assertEqual(refs.project_intervals(row, 10, policy=refs.STRICT_POLICY)["effective_intervals"], [[7, 10], [1, 8]])

    def test_structural_audit_does_not_allocate_arrays(self):
        rows = refs.parse_annotation_text(self.text)
        with mock.patch.object(refs.np, "zeros", side_effect=AssertionError("allocated targets")):
            audit = refs.audit_reference_structure(rows, {name: 10 for name in rows}, policy=refs.AUTHOR_POLICY)
        self.assertEqual(audit["records"], 2)
        self.assertEqual(audit["normal_records"], 1)
        self.assertEqual(audit["active_intervals"], 2)
        self.assertFalse(audit["label_arrays_constructed"])
        self.assertFalse(audit["anomaly_metrics_computed"])
        with self.assertRaises(ValueError):
            refs.audit_reference_structure(rows, {}, policy=refs.AUTHOR_POLICY)

    def fixture(self, text=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name)/"source.txt"
        payload = (text or self.text).encode()
        path.write_bytes(payload)
        inputs = [{"sample_id": "opaque_a", "video_path": "/fixture/Abuse901_x264.mp4", "decoded_frames": 10},
                  {"sample_id": "opaque_n", "video_path": "/fixture/Normal_Videos_999_x264.mp4", "decoded_frames": 10}]
        return path, inputs, hashlib.sha256(payload).hexdigest()

    def test_both_scoring_gates_precede_any_source_or_input_read(self):
        for sealed, replay in ((False, False), (True, False), (False, True), (1, True), (True, 1)):
            with self.subTest(sealed=sealed, replay=replay), mock.patch.object(Path, "read_bytes", side_effect=AssertionError("read source")), self.assertRaisesRegex(ValueError, "sealed"):
                refs.load_frame_references("/does/not/exist", None, expected_sha256=None,
                    policy=refs.AUTHOR_POLICY, expected_support_adjustments=None,
                    predictions_sealed=sealed, independent_replay_passed=replay)

    def test_inclusive_labels_full_support_and_readonly_normal(self):
        path, inputs, digest = self.fixture()
        labels, audit = refs.load_frame_references(str(path), inputs, expected_sha256=digest,
            policy=refs.STRICT_POLICY, expected_support_adjustments=[],
            predictions_sealed=True, independent_replay_passed=True)
        np.testing.assert_array_equal(labels["opaque_a"], [1,1,1,0,0,0,1,1,1,1])
        np.testing.assert_array_equal(labels["opaque_n"], np.zeros(10, dtype=np.uint8))
        self.assertFalse(labels["opaque_a"].flags.writeable)
        self.assertFalse(labels["opaque_n"].flags.writeable)
        self.assertFalse(audit["anomaly_metrics_computed"])

    def test_loader_requires_exact_support_adjustment_allowlist(self):
        text = self.text.replace("1 3 7 10", "0 3 7 12")
        path, inputs, digest = self.fixture(text)
        kw = dict(expected_sha256=digest, policy=refs.AUTHOR_POLICY, predictions_sealed=True, independent_replay_passed=True)
        with self.assertRaisesRegex(ValueError, "predeclared"):
            refs.load_frame_references(str(path), inputs, expected_support_adjustments=[], **kw)
        rows = refs.parse_annotation_text(text)
        adjustments = refs.audit_reference_structure(rows, {r["video_path"].split("/")[-1]:r["decoded_frames"] for r in inputs}, policy=refs.AUTHOR_POLICY)["support_adjustments"]
        labels, audit = refs.load_frame_references(str(path), inputs, expected_support_adjustments=adjustments, **kw)
        self.assertEqual(len(audit["support_adjustments"]), 2)
        np.testing.assert_array_equal(labels["opaque_a"], [1,1,1,0,0,0,1,1,1,1])

    def test_loader_rejects_hash_alias_or_input_duplicate(self):
        path, inputs, digest = self.fixture()
        kw = dict(expected_sha256=digest, policy=refs.AUTHOR_POLICY, expected_support_adjustments=[], predictions_sealed=True, independent_replay_passed=True)
        with self.assertRaisesRegex(ValueError, "identity"):
            refs.load_frame_references(str(path), inputs, **dict(kw, expected_sha256="0"*64))
        alias = path.with_name("alias.txt")
        alias.symlink_to(path)
        with self.assertRaisesRegex(ValueError, "unaliased"):
            refs.load_frame_references(str(alias), inputs, **kw)
        with self.assertRaisesRegex(ValueError, "repeat"):
            refs.load_frame_references(str(path), inputs+inputs, **kw)


if __name__ == "__main__":
    unittest.main()
