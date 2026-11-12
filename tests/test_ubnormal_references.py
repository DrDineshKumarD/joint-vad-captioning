"""Synthetic-only strict UBnormal temporal reference and isolation checks."""
from dataclasses import replace
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from vad.ubnormal_references import (TemporalTrack, frame_labels_from_tracks,
    load_evaluation_references, parse_temporal_tracks, validate_reference_mapping)


class UBnormalReferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "Scene2"
        self.root.mkdir()
        self.inputs, self.mapping = [], []
        for index, name in enumerate(("abnormal_scene_2_scenario_1", "normal_scene_2_scenario1_1")):
            video = self.root / (name + ".mp4")
            video.write_bytes(b"fixture video identity, not decodable")
            directory = self.root / (name + "_annotations")
            directory.mkdir()
            track = directory / (name + "_tracks.txt")
            payload = b"1,0,0\n2e0,4.0,5e0\n3,8,8\n"
            if index == 0:
                track.write_bytes(payload)
            sample = f"sample{index}"
            self.inputs.append({"sample_id": sample, "video_path": str(video), "frame_count": 9,
                                "width": 7, "height": 3, "source_split": "val"})
            self.mapping.append({"sample_id": sample, "video_name": name, "scene_id": 2,
                                 "is_abnormal": index == 0, "annotation_directory": str(directory),
                                 "tracks_path": str(track) if index == 0 else None,
                                 "tracks_sha256": hashlib.sha256(payload).hexdigest() if index == 0 else None})

    def test_inclusive_zero_based_endpoints_match_publisher_and_full_native_N(self):
        refs = load_evaluation_references(self.inputs, self.mapping)
        ref = refs["sample0"]
        self.assertEqual(ref.frame_indices, tuple(range(1, 10)))
        self.assertEqual(np.flatnonzero(ref.frame_targets).tolist(), [0, 4, 5, 8])
        self.assertEqual(ref.frame_targets.dtype, np.uint8)
        self.assertEqual((ref.native_width, ref.native_height), (7, 3))
        self.assertEqual(refs["sample1"].frame_targets.tolist(), [0] * 9)

    def test_scientific_notation_has_exact_decimal_semantics_not_float_rounding(self):
        tracks = parse_temporal_tracks("9.007199254740993e15,0e0,1.0000000000000000000e0", 2)
        self.assertEqual(tracks[0].object_id, 9007199254740993)
        self.assertEqual(frame_labels_from_tracks(2, tracks).tolist(), [1, 1])
        for token in ("0.0000000000000000000000001", "0.99999999999999999999999", "1.00000000000000000000001"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                parse_temporal_tracks(f"1,{token},1", 2)

    def test_unsorted_overlapping_and_single_frame_tracks_union_without_sorting(self):
        tracks = parse_temporal_tracks("2,6,7\n1,1,4\n1,3,6\n3,0,0\n", 9)
        self.assertEqual(tuple(t.start_frame_index for t in tracks), (6, 1, 3, 0))
        self.assertEqual(frame_labels_from_tracks(9, tracks).tolist(), [1] * 8 + [0])

    def test_no_clipping_rounding_implicit_columns_comments_or_bad_ids(self):
        for text in ("", "\n", "1,0", "1,0,1,2", "1 0 1", "1,0,1 # comment", "0,0,1",
                     "-1,0,1", "1,-1,1", "1,0,9", "1,3,2", "1,0,NaN", "1,0,Inf",
                     "1,0,1e9999999", "1,0,1e-99999", "１,0,1", "1,0,1\n1e0,0.0,1.0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_temporal_tracks(text, 9)

    def test_frame_count_requires_positive_python_integer(self):
        for count in (True, False, 0, -1, 3., "3", np.int64(3), None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                parse_temporal_tracks("1,0,0", count)

    def test_label_arrays_cannot_be_made_writeable(self):
        for ref in load_evaluation_references(self.inputs, self.mapping).values():
            self.assertFalse(ref.frame_targets.flags.writeable)
            with self.assertRaises(ValueError):
                ref.frame_targets.setflags(write=True)

    def test_metadata_validation_opens_no_reference_or_video_payload(self):
        with patch.object(Path, "read_bytes", side_effect=AssertionError("payload accessed")), \
             patch.object(Path, "read_text", side_effect=AssertionError("payload accessed")):
            rows = validate_reference_mapping(self.inputs, self.mapping)
        self.assertEqual(len(rows), 2)

    def test_exact_weather_variant_names_are_preserved(self):
        for suffix in ("_fog", "_fire", "_smoke"):
            inputs, mapping = copy.deepcopy(self.inputs), copy.deepcopy(self.mapping)
            old = mapping[0]["video_name"]
            name = old + suffix
            path = self.root / (name + ".mp4")
            path.write_bytes(b"synthetic weather variant")
            directory = self.root / (name + "_annotations")
            directory.mkdir()
            track = directory / (name + "_tracks.txt")
            payload = Path(mapping[0]["tracks_path"]).read_bytes()
            track.write_bytes(payload)
            inputs[0]["video_path"] = str(path)
            mapping[0].update(video_name=name, annotation_directory=str(directory), tracks_path=str(track))
            self.assertEqual(validate_reference_mapping(inputs, mapping)[0]["video_name"], name)

    def test_test_reference_gate_fails_before_any_payload_open(self):
        inputs = [dict(row, source_split="test") for row in self.inputs]
        with patch.object(Path, "read_bytes", side_effect=AssertionError("payload accessed")):
            with self.assertRaisesRegex(ValueError, "disabled"):
                load_evaluation_references(inputs, self.mapping)
        # Explicit permission only in generated fixtures, never real test data.
        self.assertEqual(len(load_evaluation_references(inputs, self.mapping, allow_test=True)), 2)

    def test_mapping_must_match_exact_unique_input_population(self):
        for mapping in (self.mapping[:-1], self.mapping + [self.mapping[0]],
                        [dict(self.mapping[0], sample_id="unknown"), self.mapping[1]],
                        [dict(self.mapping[0], target=1), self.mapping[1]]):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                validate_reference_mapping(self.inputs, mapping)

    def test_normal_designation_is_pinned_mapping_not_missing_tracks_inference(self):
        for change in ({"is_abnormal": False}, {"video_name": self.mapping[1]["video_name"]},
                       {"scene_id": 3}, {"is_abnormal": 1}):
            mapping = copy.deepcopy(self.mapping)
            mapping[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_reference_mapping(self.inputs, mapping)

    def test_normal_unexpected_track_mapping_or_existing_file_is_rejected(self):
        normal = self.mapping[1]
        mapping = copy.deepcopy(self.mapping)
        mapping[1]["tracks_path"] = self.mapping[0]["tracks_path"]
        with self.assertRaises(ValueError):
            validate_reference_mapping(self.inputs, mapping)
        track = Path(normal["annotation_directory"]) / (normal["video_name"] + "_tracks.txt")
        track.write_text("1,0,1")
        with self.assertRaises(ValueError):
            validate_reference_mapping(self.inputs, self.mapping)

    def test_track_hash_missing_utf8_and_identity_fail_without_fallback_to_new_tracks(self):
        path = Path(self.mapping[0]["tracks_path"])
        for payload in (b"1,0,1\n", b"\xff"):
            path.write_bytes(payload)
            with self.assertRaises(ValueError):
                load_evaluation_references(self.inputs, self.mapping)
        payload = b"\xff"
        self.mapping[0]["tracks_sha256"] = hashlib.sha256(payload).hexdigest()
        with self.assertRaises(ValueError):
            load_evaluation_references(self.inputs, self.mapping)
        path.unlink()
        path.with_name(path.name.replace("_tracks", "_new_tracks")).write_text("1,0,8")
        with self.assertRaises(ValueError):
            load_evaluation_references(self.inputs, self.mapping)

    def test_masks_including_one_pixel_wider_are_never_opened_or_resized(self):
        # A PNG-like file of any geometry/value cannot define temporal targets.
        mask = Path(self.mapping[0]["annotation_directory"]) / "arbitrary_wider_mask.png"
        mask.write_bytes(b"synthetic object IDs at width W+1")
        original = Path.read_bytes
        opened = []
        def read(path):
            opened.append(str(path))
            if path.suffix == ".png":
                raise AssertionError("Temporal reader opened spatial labels")
            return original(path)
        with patch.object(Path, "read_bytes", read):
            refs = load_evaluation_references(self.inputs, self.mapping)
        self.assertEqual(opened, [self.mapping[0]["tracks_path"]])
        self.assertEqual(np.flatnonzero(refs["sample0"].frame_targets).tolist(), [0, 4, 5, 8])

    def test_paths_aliases_inconsistent_scene_and_leaked_input_labels_fail(self):
        for change in ({"video_path": "relative.mp4"}, {"width": 0}, {"frame_count": True},
                       {"binary_target": 1}, {"source_split": "validation"}, {"sample_id": "sample1"}):
            inputs = copy.deepcopy(self.inputs)
            inputs[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_reference_mapping(inputs, self.mapping)
        mapping = copy.deepcopy(self.mapping)
        mapping[0]["tracks_path"] = str(self.root / "outside_tracks.txt")
        with self.assertRaises(ValueError):
            validate_reference_mapping(self.inputs, mapping)

    def test_handcrafted_invalid_track_objects_cannot_bypass_strict_labels(self):
        track = TemporalTrack(1, 0, 1)
        for tracks in ([track], (replace(track, object_id=0),), (replace(track, start_frame_index=True),),
                       (replace(track, end_frame_index_inclusive=9),), (track, track), ((1, 0, 1),)):
            with self.subTest(tracks=tracks), self.assertRaises(ValueError):
                frame_labels_from_tracks(9, tracks)


if __name__ == "__main__":
    unittest.main()
