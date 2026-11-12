"""Synthetic reference fixtures only. Real ShanghaiTech label values stay sealed."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from vad.shanghaitech_references import validate_reference_mapping,load_evaluation_references


class ShanghaiTechReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        frames=self.root/'frames/01_0014';frames.mkdir(parents=True)
        frame_dir=self.root/'test_frame_mask';frame_dir.mkdir()
        pixel_dir=self.root/'test_pixel_mask';pixel_dir.mkdir()
        paths=[]
        for i in range(4):
            path=frames/f'{i:03}.jpg';path.write_text('input placeholder, never decoded by reference reader');paths.append(str(path))
        self.frame=frame_dir/'01_0014.npy';self.pixel=pixel_dir/'01_0014.npy'
        self.targets=np.array([0,1,1,0],dtype=np.uint8)
        self.masks=np.zeros((4,3,5),dtype=np.uint8);self.masks[1:3,0,4]=1
        np.save(self.frame,self.targets);np.save(self.pixel,self.masks)
        self.inputs=[{'sample_id':'test_01_0014','frame_paths':paths,'frame_indices':[1,2,3,4],
                      'frame_count':4,'width':5,'height':3,'source_split':'test'}]
        self.refs=[{'sample_id':'test_01_0014','frame_indices':[1,2,3,4],
                    'frame_mask_path':str(self.frame),'pixel_mask_path':str(self.pixel)}]

    def test_metadata_validation_does_not_read_arrays(self):
        with patch('numpy.load',side_effect=AssertionError('targetvaluesopened')):
            rows=validate_reference_mapping(self.inputs,self.refs)
        self.assertEqual(rows[0]['frame_count'],4)

    def test_exact_frame_pixel_agreement_and_native_edge_pixel(self):
        result=load_evaluation_references(self.inputs,self.refs,include_pixel_masks=True)['test_01_0014']
        np.testing.assert_array_equal(result.frame_targets,self.targets)
        self.assertTrue(result.pixel_masks[1,0,4])
        self.assertEqual(result.pixel_masks.shape,(4,3,5))
        self.assertFalse(result.pixel_masks.flags.writeable)
        self.assertFalse(result.frame_targets.flags.writeable)
        self.assertIsNone(load_evaluation_references(self.inputs,self.refs)['test_01_0014'].pixel_masks)

    def test_shape_orientation_and_nonbinary_dtype_fail(self):
        for array in (self.masks.transpose(1,2,0),self.masks[:,:,::-1].copy()[:,:,:4],
                      self.masks.astype(np.float32),self.masks*255):
            np.save(self.pixel,array)
            with self.assertRaises(ValueError):load_evaluation_references(self.inputs,self.refs)

    def test_disagreement_fails_without_choosing_a_label_source(self):
        np.save(self.frame,np.ones(4,dtype=np.uint8))
        with self.assertRaisesRegex(ValueError,'disagree'):load_evaluation_references(self.inputs,self.refs)

    def test_frame_vector_cannot_be_squeezed_or_thresholded(self):
        for values in (self.targets[:,None],self.targets.astype(np.float64),self.targets*2):
            np.save(self.frame,values)
            with self.assertRaises(ValueError):load_evaluation_references(self.inputs,self.refs)

    def test_pickle_and_fortran_pixel_arrays_fail(self):
        for values in (np.array([{}],dtype=object),np.asfortranarray(self.masks)):
            np.save(self.pixel,values)
            with self.assertRaises(ValueError):load_evaluation_references(self.inputs,self.refs)

    def test_bad_membership_split_indices_and_reference_fields_fail(self):
        for mutate in (lambda rows:rows[0].update(source_split='train'),
                       lambda rows:rows[0].update(frame_indices=[0,1,2,3]),
                       lambda rows:rows[0].update(caption='secret'),
                       lambda rows:rows[0].update(frame_paths=rows[0]['frame_paths'][::-1])):
            rows=copy.deepcopy(self.inputs);mutate(rows)
            with self.assertRaises(ValueError):validate_reference_mapping(rows,self.refs)
        for refs in ([],self.refs*2,[dict(self.refs[0],binary_label=1)]):
            with self.assertRaises(ValueError):validate_reference_mapping(self.inputs,refs)

    def test_reference_alias_or_wrong_basename_fails(self):
        refs=copy.deepcopy(self.refs);refs[0]['pixel_mask_path']=str(self.frame)
        with self.assertRaises(ValueError):validate_reference_mapping(self.inputs,refs)

    def test_header_fortran_even_for_vector_and_trailing_payload_are_rejected(self):
        import struct
        import io
        header={'descr':'|u1','fortran_order':True,'shape':(4,)}
        with self.frame.open('wb') as output:
            np.lib.format.write_array_header_1_0(output,header)
            output.write(self.targets.tobytes())
        with self.assertRaises(ValueError):load_evaluation_references(self.inputs,self.refs)
        np.save(self.frame,self.targets)
        with self.frame.open('ab') as output:output.write(b'unsupported trailing bytes')
        with self.assertRaises(ValueError):load_evaluation_references(self.inputs,self.refs)

    def test_object_dtype_or_mixed_binary_is_never_coerced(self):
        np.save(self.frame,self.targets.astype(object))
        with self.assertRaises(ValueError):load_evaluation_references(self.inputs,self.refs)


if __name__=='__main__':unittest.main()
