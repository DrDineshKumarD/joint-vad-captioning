"""Generated-fixture parity for a representation-only publisher format reader."""
from argparse import Namespace
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import score_ped2_locked_struct_annotations as scorer
from vad.ped2_references import (
    load_evaluation_references as load_original_references,
    parse_interval_annotations as parse_original_intervals,
)
from vad.ped2_reference_struct_adapter import load_evaluation_references, parse_interval_annotations
from vad.utils import file_hash


class Ped2StructLiteralTests(unittest.TestCase):
    counts = {'Test001': 6, 'Test002': 4}

    def test_whitespace_comments_and_order_preserve_original_interval_targets(self):
        expected = parse_original_intervals('gt_frame{1}=[2:3 5:6];gt_frame{2}=[1 4];', self.counts)
        actual = parse_interval_annotations('''% Only generated metadata.
            TestVideoFile = { }; % one empty initializer
            TestVideoFile{end + 1}.gt_frame = [2 : 3 5:6];
            TestVideoFile { end+1 } . gt_frame = [1,4]; % canonical second clip
            ''', self.counts)
        self.assertEqual(list(actual), ['Test001', 'Test002'])
        for sample in expected:
            np.testing.assert_array_equal(actual[sample], expected[sample])

    def test_empty_and_full_intervals_still_use_original_one_based_inclusive_ranges(self):
        actual = parse_interval_annotations('TestVideoFile={};TestVideoFile{end+1}.gt_frame=[];'
                                            'TestVideoFile{end+1}.gt_frame=[1:4];', self.counts)
        self.assertFalse(actual['Test001'].any())
        self.assertTrue(actual['Test002'].all())

    def test_exact_initializer_and_append_count_are_mandatory(self):
        appends = 'TestVideoFile{end+1}.gt_frame=[];TestVideoFile{end+1}.gt_frame=[];'
        for text in (appends, 'TestVideoFile={};', 'TestVideoFile={};TestVideoFile{end+1}.gt_frame=[];',
                     'TestVideoFile={};' + appends + 'TestVideoFile{end+1}.gt_frame=[];',
                     'TestVideoFile={};TestVideoFile={};' + appends,
                     'TestVideoFile={[]};' + appends):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_interval_annotations(text, self.counts)

    def test_nonliteral_indices_extra_fields_header_assignments_and_code_are_rejected(self):
        for first in ('TestVideoFile{1}.gt_frame=[];', 'TestVideoFile{end+2}.gt_frame=[];',
                      'TestVideoFile{end+1}.gt_frame=ones(1,6);',
                      'TestVideoFile{end+1}.other=[];', 'gt_frame{1}=[];',
                      'TestVideoFile{end+1}.gt_frame=[1+1];',
                      "TestVideoFile{end+1}.filename='Test001';", "system('bad');",
                      'TestVideoFile{end+1}.gt_frame=[1:2:5];',
                      'function [TestVideoFile] = UCSDped2\n',
                      'TestVideoFile{end+1}.gt_frame=[];\x00'):
            text = 'TestVideoFile={};' + first + 'TestVideoFile{end+1}.gt_frame=[];'
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_interval_annotations(text, self.counts)

    def test_old_interval_bounds_overlap_and_sorting_rejections_are_preserved(self):
        for interval in ('[0:2]', '[1:7]', '[4:2]', '[1:3 3:4]', '[5 2]', '[1.5]', '[-1]', '[true]'):
            text = f'TestVideoFile={{}};TestVideoFile{{end+1}}.gt_frame={interval};TestVideoFile{{end+1}}.gt_frame=[];'
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                parse_interval_annotations(text, self.counts)


class Ped2StructReferenceParityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.annotation = self.root / 'synthetic.m'
        self.legacy = 'gt_frame{1}=[2:3];gt_frame{2}=[];'
        self.struct = 'TestVideoFile={};TestVideoFile{end+1}.gt_frame=[2:3];TestVideoFile{end+1}.gt_frame=[];'
        self.annotation.write_text(self.struct)
        self.inputs, self.mapping = [], []
        for sample in ('Test001', 'Test002'):
            input_dir, mask_dir = self.root / sample, self.root / (sample + '_gt')
            input_dir.mkdir()
            mask_dir.mkdir()
            inputs, masks = [], []
            for index in range(1, 5):
                frame, mask = input_dir / f'{index:03}.tif', mask_dir / f'{index:03}.bmp'
                frame.write_text('Synthetic input placeholder; not decoded by reference reader.')
                pixels = np.zeros((3, 5), dtype=np.uint8)
                if sample == 'Test001' and index in (2, 3):
                    pixels[0, 4] = 255
                Image.fromarray(pixels).save(mask)
                inputs.append(str(frame))
                masks.append(str(mask))
            self.inputs.append({'sample_id': sample, 'source_split': 'test', 'frame_count': 4,
                                'frame_indices': [1, 2, 3, 4], 'frame_paths': inputs, 'width': 5, 'height': 3})
            self.mapping.append({'sample_id': sample, 'frame_indices': [1, 2, 3, 4],
                                 'mask_paths': masks, 'annotation_file': str(self.annotation)})

    def test_native_masks_match_original_reader_bit_for_bit(self):
        self.annotation.write_text(self.legacy)
        old = load_original_references(self.inputs, self.mapping, include_pixel_masks=True)
        self.annotation.write_text(self.struct)
        new = load_evaluation_references(self.inputs, self.mapping, include_pixel_masks=True)
        for sample in old:
            self.assertEqual(old[sample].frame_indices, new[sample].frame_indices)
            self.assertEqual((old[sample].native_width, old[sample].native_height),
                             (new[sample].native_width, new[sample].native_height))
            np.testing.assert_array_equal(old[sample].frame_targets, new[sample].frame_targets)
            np.testing.assert_array_equal(old[sample].pixel_masks, new[sample].pixel_masks)
        self.assertTrue(new['Test001'].pixel_masks[1, 0, 4])
        self.assertFalse(new['Test001'].frame_targets.flags.writeable)
        self.assertFalse(new['Test001'].pixel_masks.flags.writeable)

    def test_interval_disagreement_fails_without_alternative_reference_selection(self):
        self.annotation.write_text(self.struct.replace('[2:3]', '[1:3]'))
        with self.assertRaisesRegex(ValueError, 'disagree.*evaluation stopped'):
            load_evaluation_references(self.inputs, self.mapping)

    def test_native_geometry_nonbinary_values_and_mixed_encoding_rejections_unchanged(self):
        path = self.mapping[0]['mask_paths'][1]
        for pixels in (np.zeros((5, 3), np.uint8), np.full((3, 5), 2, np.uint8), np.ones((3, 5), np.uint8)):
            Image.fromarray(pixels).save(path)
            with self.subTest(shape=pixels.shape), self.assertRaises(ValueError):
                load_evaluation_references(self.inputs, self.mapping)


class Ped2StructScoringGateTests(unittest.TestCase):
    def test_original_prediction_lock_failure_never_calls_new_reference_reader(self):
        args = Namespace(inference_directory=Path('/synthetic/no-inference'), output_directory=Path('/synthetic/no-output'))
        with patch.object(scorer, 'load_locked_predictions', side_effect=ValueError('sealed predictions changed')), \
                patch('vad.ped2_reference_struct_adapter.load_evaluation_references', side_effect=AssertionError('target read')) as reader:
            with self.assertRaisesRegex(ValueError, 'sealed predictions changed'):
                scorer.run_scoring(args)
            reader.assert_not_called()

    def test_format_config_preserves_semantics_and_binds_original_registry_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            registry = root / 'prediction_registry.json'
            registry.write_text('synthetic sealed prediction registry')
            protocol = root / 'format_protocol.txt'
            protocol.write_text('Synthetic representation-only protocol.')
            config_path = root / 'format.json'
            failed = root / 'preserved-failed'
            failed.mkdir()
            old_status = failed / 'status.json'
            old_status.write_text(json.dumps({'status': 'failed', 'anomaly_metrics_started': False,
                'anomaly_metrics_completed': False, 'anomaly_metrics_computed': False}))
            old_lock = failed / 'evaluation_lock.json'
            old_lock.write_text(json.dumps({'test_targets_read_at_lock': False,
                                           'prediction_registry_sha256': file_hash(registry)}))
            configuration = {**scorer.EXPECTED_FORMAT, 'original_prediction_registry_sha256': file_hash(registry),
                'original_inference_directory': str(root), 'new_scoring_directory': str(root / 'new'),
                'preserved_failed_scoring_directory': str(failed),
                'preserved_failed_status_sha256': file_hash(old_status),
                'original_evaluation_lock_sha256': file_hash(old_lock)}
            config_path.write_text(json.dumps(configuration))
            args = Namespace(inference_directory=root, output_directory=root / 'new',
                             format_protocol=protocol, format_config=config_path)
            result, pins = scorer.audit_format_files(args, {})
            self.assertEqual(result, configuration)
            self.assertIn(str(config_path), pins)
            for mutation in ({'semantic_changes_allowed': True}, {'expected_parent_count': 11},
                             {'original_prediction_registry_sha256': 'changed'},
                             {'interval_semantics': 'shifted_boundaries'},
                             {'original_metric_started': True}, {'source_model_or_score_changes_allowed': True},
                             {'preserved_failed_status_sha256': 'changed'},
                             {'original_evaluation_lock_sha256': 'changed'},
                             {'original_inference_directory': str(root / 'other')},
                             {'new_scoring_directory': str(root / 'other')}):
                config_path.write_text(json.dumps({**configuration, **mutation}))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    scorer.audit_format_files(args, {})


if __name__ == '__main__':
    unittest.main()
