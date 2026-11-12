from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

import vad.ped1_native as ped1

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prepare_ped1_native', ROOT/'scripts/prepare_ped1_native_20261022.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class Ped1NativeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.failure_bytes = b'fixture known unreadable TIFF\0'
        self.failure_sha = hashlib.sha256(self.failure_bytes).hexdigest()
        self.patches = [mock.patch.object(ped1,'KNOWN_FAILURE_SHA256',self.failure_sha),
                        mock.patch.object(ped1,'KNOWN_FAILURE_BYTES',len(self.failure_bytes))]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.temporary.cleanup()

    def parent(self, name='Test017', count=200, split='test', failure=True):
        directory = self.root/('Test' if split == 'test' else 'Train')/name
        directory.mkdir(parents=True)
        paths = []
        for index in range(1,count+1):
            path = directory/f'{index:03d}.tif'
            Image.fromarray(np.full((3,5),index%256,np.uint8)).save(path)
            paths.append(str(path))
        if failure:
            Path(paths[141]).write_bytes(self.failure_bytes)
        return {'sample_id':name,'official_split':split,'frame_paths':paths,
                'frame_indices':list(range(1,count+1)),'frame_count':count}

    def scan(self, row):
        return ped1.scan_parent(row,missing_frame_policy=ped1.MISSING_FRAME_POLICY,
                                declared_failure_sha256=self.failure_sha)

    def dataset(self,row,**kwargs):
        return ped1.Ped1ImputedFrameDataset([ped1.sanitized_input(row,row['official_split'])],
            {'size':[3,5]},missing_frame_policy=ped1.MISSING_FRAME_POLICY,
            declared_failure_sha256=self.failure_sha,**kwargs)

    def test_known_failure_retains200_raw_positions_and_exact_byte_inventory(self):
        row = self.parent()
        scanned, audit = self.scan(row)
        self.assertEqual(len(audit),200)
        self.assertEqual(sum(a['decode_status']=='observed' for a in audit),199)
        self.assertEqual(scanned['frame_indices'],list(range(1,201)))
        self.assertEqual(scanned['input_frame_indices'][140:143],[141,141,143])
        self.assertEqual(scanned['input_observed_frame_mask'][140:143],[True,False,True])
        self.assertEqual(scanned['endpoint_frame_mask'],scanned['input_observed_frame_mask'])
        self.assertEqual(audit[141]['sha256'],self.failure_sha)
        self.assertIsNone(audit[141]['decoded_rgb24_sha256'])
        self.assertEqual(audit[141]['effective_rgb24_sha256'],audit[140]['decoded_rgb24_sha256'])
        self.assertEqual(Path(row['frame_paths'][141]).read_bytes(),self.failure_bytes)
        with Image.open(row['frame_paths'][0]) as image:
            expected = hashlib.sha256(np.array(image.convert('RGB'),np.uint8).tobytes()).hexdigest()
        self.assertEqual(audit[0]['decoded_rgb24_sha256'],expected)

    def test_additional_decode_failure_and_wrong_failure_bytes_fail_closed(self):
        row = self.parent()
        path = Path(row['frame_paths'][72])
        path.write_bytes(b'unexpected corrupt frame')
        with self.assertRaisesRegex(ValueError,'Unexpected raw frame decode failure'):
            self.scan(row)
        Image.fromarray(np.zeros((3,5),np.uint8)).save(path)
        Path(row['frame_paths'][141]).write_bytes(b'changed known failure')
        with self.assertRaisesRegex(ValueError,'bytes changed'):
            self.scan(row)

    def test_same_decode_failure_elsewhere_is_not_permitted(self):
        row = self.parent(name='Test018',failure=True)
        with self.assertRaisesRegex(ValueError,'Unexpected raw frame decode failure'):
            self.scan(row)

    def test_no_dynamic_fallback_if_input_changes_after_preparation(self):
        scanned, _ = self.scan(self.parent())
        dataset = self.dataset(scanned)
        Path(scanned['frame_paths'][0]).write_bytes(b'new failure after preparation')
        with self.assertRaisesRegex(RuntimeError,'input decode failed'):
            dataset[0]

    def test_decoder_that_now_succeeds_on_the_known_bytes_requires_policy_review(self):
        scanned, _ = self.scan(self.parent())
        original_open = ped1.Image.open
        def repaired_decoder(path,*args,**kwargs):
            if Path(path) == Path(scanned['frame_paths'][141]):
                return original_open(scanned['frame_paths'][140])
            return original_open(path,*args,**kwargs)
        with mock.patch.object(ped1.Image,'open',side_effect=repaired_decoder):
            with self.assertRaisesRegex(ValueError,'decoded successfully'):
                self.dataset(scanned)

    def test_geometry_mismatch_is_not_a_missing_frame_fallback(self):
        row = self.parent(name='Train001',split='train',failure=False)
        Image.fromarray(np.zeros((4,5),np.uint8)).save(row['frame_paths'][33])
        with self.assertRaisesRegex(ValueError,'dimensions change'):
            self.scan(row)

    def test_window_masks_separate_timeline_observation_endpoints_and_input_source(self):
        scanned, _ = self.scan(self.parent())
        dataset = self.dataset(scanned)
        affected = []
        covered = set()
        observed_score_region = set()
        # Do not even open the failed raw TIFF during input loading.
        original_open = ped1.Image.open
        def guarded_open(path,*args,**kwargs):
            if Path(path) == Path(scanned['frame_paths'][141]):
                raise AssertionError('Failed raw142 must not be used as pixels.')
            return original_open(path,*args,**kwargs)
        with mock.patch.object(ped1.Image,'open',side_effect=guarded_open):
            for window in dataset:
                native = window['original_frame_indices'].tolist()
                covered.update(native)
                self.assertTrue(window['valid_frame_mask'].all())
                if 142 in native:
                    affected.append(window['clip_start_frame'])
                    observed_score_region.update(native)
                    index = native.index(142)
                    self.assertEqual(window['input_source_frame_indices'][index].item(),141)
                    self.assertFalse(window['input_observed_frame_mask'][index])
                    self.assertFalse(window['endpoint_frame_mask'][index])
                    self.assertTrue(window['imputed_frame_mask'][index])
                    if 141 in native:
                        self.assertTrue(torch.equal(window['video'][:,index],window['video'][:,native.index(141)]))
        self.assertEqual(covered,set(range(1,201)))
        self.assertEqual(affected,[129,137])
        self.assertEqual(observed_score_region,set(range(129,153)))

    def test_short_normal_parent_padding_is_not_imputation_or_endpoint_support(self):
        scanned, _ = self.scan(self.parent(name='Train001',count=3,split='train',failure=False))
        window = self.dataset(scanned,window_frames=4,stride_frames=2)[0]
        self.assertEqual(window['original_frame_indices'].tolist(),[1,2,3,3])
        self.assertEqual(window['valid_frame_mask'].tolist(),[True,True,True,False])
        self.assertEqual(window['input_observed_frame_mask'].tolist(),[True,True,True,False])
        self.assertEqual(window['endpoint_frame_mask'].tolist(),[True,True,True,False])
        self.assertEqual(window['imputed_frame_mask'].tolist(),[False]*4)
        self.assertEqual(window['repeated_frame_mask'].tolist(),[False,False,False,True])

    def test_labels_references_and_invalid_mapping_are_rejected(self):
        scanned, _ = self.scan(self.parent())
        sanitized = ped1.sanitized_input(scanned,'test')
        for extra in ('label','reference_path','mask_paths'):
            bad = dict(sanitized,**{extra:1})
            with self.assertRaisesRegex(ValueError,'target-free'):
                ped1.Ped1ImputedFrameDataset([bad],{'size':4},missing_frame_policy=ped1.MISSING_FRAME_POLICY,declared_failure_sha256=self.failure_sha)
        for key,value in (('input_frame_indices',142),('input_observed_frame_mask',True),('endpoint_frame_mask',True)):
            bad = copy.deepcopy(scanned)
            bad[key][141] = value
            with self.assertRaises(ValueError):
                self.dataset(bad)
        bad = copy.deepcopy(scanned)
        bad['input_frame_indices'][142] = 141
        with self.assertRaisesRegex(ValueError,'Only the declared'):
            self.dataset(bad)

    def test_explicit_policy_and_exact_known_sha_are_required(self):
        row = self.parent()
        with self.assertRaisesRegex(ValueError,'Explicitly declare'):
            ped1.scan_parent(row,missing_frame_policy='skip',declared_failure_sha256=self.failure_sha)
        with self.assertRaisesRegex(ValueError,'SHA256'):
            ped1.scan_parent(row,missing_frame_policy=ped1.MISSING_FRAME_POLICY,declared_failure_sha256='0'*64)

    def test_raw_byte_mutation_during_decode_is_detected(self):
        row = self.parent(name='Train001',count=1,split='train',failure=False)
        real_hash = ped1.file_hash
        with mock.patch.object(ped1,'file_hash',side_effect=[real_hash(row['frame_paths'][0]),'0'*64]):
            with self.assertRaisesRegex(ValueError,'changed while'):
                self.scan(row)

    def test_whole_transitive_raw_or_rgb_groups_remain_disjoint_and_deterministic(self):
        def row(name,raw,rgb):
            return {'sample_id':name,'sequence_sha256':raw,'effective_rgb24_sequence_sha256':rgb}
        rows = [row('a','x','1'),row('b','x','2'),row('c','y','2'),
                row('d','z','3'),row('e','q','4'),row('f','w','5')]
        train,val,excluded = ped1.partition_normal_groups(rows,[],validation_clips=3,seed=42)
        self.assertFalse(excluded)
        locations = {r['sample_id']:split for split,group in [('train',train),('val',val)] for r in group}
        self.assertEqual(len({locations[n] for n in ('a','b','c')}),1)
        result2 = ped1.partition_normal_groups(list(reversed(rows)),[],validation_clips=3,seed=42)
        self.assertEqual((train,val,excluded),result2)
        _,_,excluded = ped1.partition_normal_groups(rows,[row('test','none','2')],validation_clips=1,seed=42)
        self.assertEqual(excluded,['a','b','c'])

    def test_requested_whole_group_holdout_must_be_possible(self):
        rows = [{'sample_id':str(i),'sequence_sha256':'same','effective_rgb24_sequence_sha256':'same'} for i in range(4)]
        with self.assertRaisesRegex(ValueError,'Cannot create'):
            ped1.partition_normal_groups(rows,[],validation_clips=1)
        with self.assertRaises(ValueError):
            ped1.partition_normal_groups(rows,[],validation_clips=True)

    def test_reference_metadata_accepts_unreadable_contents_without_opening(self):
        row = self.parent(name='Test001',failure=False)
        temporal = self.root/'Test/UCSDped1.m'
        temporal.write_bytes(b'not valid MATLAB; this content must not be parsed')
        masks = self.root/'Test/Test001_gt'
        masks.mkdir()
        for index in range(1,201):
            (masks/f'{index:03d}.bmp').write_bytes(b'not valid pixels')
        with mock.patch.object(ped1.Image,'open',side_effect=AssertionError('No references decoded')):
            mapping = ped1.reference_paths_metadata(self.root,[row])
        self.assertEqual(len(mapping[0]['pixel_reference_paths']),200)
        self.assertFalse(mapping[0]['reference_file_contents_read'])
        self.assertFalse(mapping[0]['reference_pixel_values_decoded'])

    def test_official_parent_membership_and_aliases_fail_closed(self):
        self.parent(name='Train001',split='train',failure=False)
        self.parent(name='Test001',failure=False)
        rows = ped1.official_membership(self.root,expected_counts={'train':1,'test':1})
        self.assertEqual([r['sample_id'] for r in rows],['Train001','Test001'])
        path = self.root/'Train/Train001/002.tif'
        path.unlink()
        path.symlink_to(self.root/'Train/Train001/001.tif')
        with self.assertRaisesRegex(ValueError,'symbolic links'):
            ped1.official_membership(self.root,expected_counts={'train':1,'test':1})

    def test_preparer_guards_existing_output_and_unreviewed_policy_before_raw_reads(self):
        output = self.root/'output'
        output.mkdir()
        with self.assertRaises(FileExistsError):
            prepare.build_package(self.root/'missing',output,missing_frame_policy='bad',declared_failure_sha256='bad')
        output.rmdir()
        with self.assertRaisesRegex(ValueError,'Explicit frozen'):
            prepare.build_package(self.root/'missing',output,missing_frame_policy='bad',declared_failure_sha256='bad')
        self.assertFalse(output.exists())

    def test_production_preparer_rejects_wrong_official_geometry(self):
        scanned, inventory = self.scan(self.parent(name='Train001',count=1,split='train',failure=False))
        with mock.patch.object(prepare,'official_membership',return_value=[scanned]), \
             mock.patch.object(prepare,'scan_parent',return_value=(scanned,inventory)):
            with self.assertRaisesRegex(ValueError,'native geometry238x158'):
                prepare.build_package(self.root,self.root.parent/'not_created_ped1_geometry_fixture',
                    missing_frame_policy=prepare.MISSING_FRAME_POLICY,
                    declared_failure_sha256=prepare.KNOWN_FAILURE_SHA256)


if __name__ == '__main__':
    unittest.main()
