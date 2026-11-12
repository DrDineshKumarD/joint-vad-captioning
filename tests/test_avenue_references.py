"""Synthetic fixtures only. Never reads actual Avenue target values."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

from vad.avenue_references import load_evaluation_references,validate_reference_mapping


class AvenueReferenceTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.inputs=[];self.references=[]
        for number in (1,2):
            sample=f'AvenueTest{number:03d}'
            video=self.root/f'{number:02d}.avi';video.write_text('not decoded by reference loader')
            path=self.root/f'{number}_label.mat'
            cells=np.empty((1,4),dtype=object)
            for index in range(4):
                cells[0,index]=np.zeros((3,5),dtype=np.uint8)
                if number==1 and index in (1,2):cells[0,index][0,4]=1
            savemat(path,{'volLabel':cells},do_compression=True)
            self.inputs.append({'sample_id':sample,'video_path':str(video),'frame_count':4,
                                'width':5,'height':3,'source_split':'test'})
            self.references.append({'sample_id':sample,'annotation_file':str(path),
                'mat_variable':'volLabel','cell_shape':[1,4],'matlab_class':'cell','use':'synthetic fixture'})

    def synthetic_cells(self):
        cells=np.empty((1,4),dtype=object)
        for index in range(4):cells[0,index]=np.zeros((3,5),dtype=np.uint8)
        return cells

    def replace(self,cells,extra=None):
        content={'volLabel':cells};content.update(extra or {})
        savemat(self.references[0]['annotation_file'],content)

    def test_metadata_validation_never_reads_reference_values_or_mat_headers(self):
        with patch('vad.avenue_references.loadmat',side_effect=AssertionError('value read')), \
             patch('vad.avenue_references.whosmat',side_effect=AssertionError('header read')):
            rows=validate_reference_mapping(self.inputs[::-1],self.references[::-1])
        self.assertEqual([row['sample_id'] for row in rows],['AvenueTest001','AvenueTest002'])

    def test_publisher_cell_order_and_any_native_border_pixel(self):
        refs=load_evaluation_references(self.inputs,self.references,include_pixel_masks=True)
        one,two=refs['AvenueTest001'],refs['AvenueTest002']
        np.testing.assert_array_equal(one.frame_targets,[0,1,1,0])
        self.assertEqual(one.frame_indices,(1,2,3,4))
        self.assertEqual(one.pixel_masks.shape,(4,3,5))
        self.assertTrue(one.pixel_masks[1,0,4])
        self.assertFalse(two.frame_targets.any())
        self.assertFalse(one.frame_targets.flags.writeable)
        self.assertFalse(one.pixel_masks.flags.writeable)
        self.assertIsNone(load_evaluation_references(self.inputs,self.references)['AvenueTest001'].pixel_masks)

    def test_logical_integer_and_exact_zero_one_float_are_binary(self):
        for dtype in (np.bool_,np.uint8,np.int16,np.float64):
            cells=self.synthetic_cells()
            for index in range(4):cells[0,index]=cells[0,index].astype(dtype)
            cells[0,3][2,4]=1
            self.replace(cells)
            np.testing.assert_array_equal(load_evaluation_references(self.inputs,self.references)['AvenueTest001'].frame_targets,[0,0,0,1])

    def test_nonbinary_nonfinite_complex_and_unknown_channels_fail(self):
        for pixels in (np.full((3,5),255,dtype=np.uint8),np.full((3,5),.5),
                       np.full((3,5),np.nan),np.full((3,5),np.inf),
                       np.zeros((3,5),dtype=np.complex64),np.zeros((3,5,3),dtype=np.uint8)):
            cells=self.synthetic_cells();cells[0,1]=pixels;self.replace(cells)
            with self.subTest(shape=pixels.shape,dtype=pixels.dtype),self.assertRaisesRegex(ValueError,'native geometry.*binary'):
                load_evaluation_references(self.inputs,self.references)

    def test_transpose_column_or_flat_array_are_not_guessed(self):
        cells=self.synthetic_cells();cells[0,1]=np.zeros((5,3),dtype=np.uint8);self.replace(cells)
        with self.assertRaisesRegex(ValueError,'native geometry'):
            load_evaluation_references(self.inputs,self.references)
        for cells in (self.synthetic_cells().T,np.zeros((4,3,5),dtype=np.uint8)):
            self.replace(cells)
            with self.assertRaisesRegex(ValueError,'variable schema'):
                load_evaluation_references(self.inputs,self.references)

    def test_extra_variables_missing_or_corrupt_mat_fail(self):
        self.replace(self.synthetic_cells(),{'unexpected':np.ones((1,1))})
        with self.assertRaisesRegex(ValueError,'variable schema'):
            load_evaluation_references(self.inputs,self.references)
        Path(self.references[0]['annotation_file']).write_text('corrupt')
        with self.assertRaisesRegex(ValueError,'Invalid Avenue reference'):
            load_evaluation_references(self.inputs,self.references)

    def test_schema_alignment_and_separation_fail_closed(self):
        for change in ({'source_split':'train'},{'frame_count':True},{'annotation_file':'secret'},
                       {'sample_id':'AvenueTest002'},{'video_path':str(self.root/'02.avi')}):
            inputs=copy.deepcopy(self.inputs);inputs[0].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate_reference_mapping(inputs,self.references)
        for change in ({'cell_shape':[4,1]},{'cell_shape':[1,True]}, {'mat_variable':'other'},
                       {'annotation_file':self.references[1]['annotation_file']},{'binary_label':1}):
            refs=copy.deepcopy(self.references);refs[0].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate_reference_mapping(self.inputs,refs)
        for refs in (self.references[:1],[self.references[0]]*2):
            with self.assertRaises(ValueError):validate_reference_mapping(self.inputs,refs)
        with self.assertRaises(ValueError):load_evaluation_references(self.inputs,self.references,include_pixel_masks=1)


if __name__=='__main__':unittest.main()
