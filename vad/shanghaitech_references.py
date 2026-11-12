"""Strict future evaluation-only ShanghaiTech NPY readers.

Import and metadata validation never load target values. The explicit load call
requires exact native (T,) binary0/1 frame labels and native C-order(T,H,W)
binary0/1 pixel masks; frame labels must equal any-positive native pixel. No
orientation inference, cropping, resizing, nonzero thresholding or pickle exists.
Only synthetic fixtures exercise this reader during target-free preparation.
"""
from __future__ import annotations
from collections.abc import Mapping, Sequence
from pathlib import Path
import math
import re
import numpy as np
from .ped2_references import EvaluationReference

_INPUT_FIELDS=frozenset({'sample_id','frame_paths','frame_indices','frame_count','width','height','source_split'})
_REQUIRED_REFERENCE=frozenset({'sample_id','frame_indices','frame_mask_path','pixel_mask_path'})
_OPTIONAL_REFERENCE=frozenset({'use','frame_mask_path_header','pixel_mask_path_header',
    'frame_mask_path_sha256','pixel_mask_path_sha256','frame_mask_path_stat','pixel_mask_path_stat'})
_ID=re.compile(r'test_([0-9]{2}_[0-9]{4})')


def _positive_int(value,name):
    if type(value) is not int or value<1:
        raise ValueError(name+' must be a positive integer.')
    return value


def validate_reference_mapping(input_records,reference_rows):
    """Validate exact parent IDs and numeric filenames without reading values."""
    for rows in (input_records,reference_rows):
        if isinstance(rows,(str,bytes)) or not isinstance(rows,Sequence) or not rows:
            raise ValueError('Inputs/references must be nonempty sequences.')
    inputs,all_paths={},set()
    for row in input_records:
        if not isinstance(row,Mapping) or set(row)!=_INPUT_FIELDS:
            raise ValueError('Only sanitized native test input records are accepted.')
        sample=row['sample_id']
        match=_ID.fullmatch(sample) if isinstance(sample,str) else None
        if match is None or sample in inputs or row['source_split']!='test':
            raise ValueError('Unique prefixed official test IDs and test source_split are required.')
        count=_positive_int(row['frame_count'],'frame_count')
        width,height=(_positive_int(row[key],key) for key in ('width','height'))
        if (not isinstance(row['frame_indices'],list) or
            any(type(index)is not int for index in row['frame_indices']) or
            row['frame_indices']!=list(range(1,count+1))):
            raise ValueError('Native frame_indices must equal1..N exactly.')
        values=row['frame_paths']
        if not isinstance(values,list) or len(values)!=count:
            raise ValueError('frame_paths must cover all native frames.')
        paths=[]
        for zero_index,value in enumerate(values):
            if not isinstance(value,str):raise ValueError('Input path must be a string.')
            path=Path(value)
            if (not path.is_absolute() or not path.is_file() or path.suffix.lower()!='.jpg'
                or not path.stem.isdigit() or int(path.stem)!=zero_index
                or path.parent.name!=match.group(1)):
                raise ValueError('JPG filenames must align exactly0..N-1 with native1..N.')
            paths.append(path.resolve())
        if len(set(paths))!=count or all_paths.intersection(paths):
            raise ValueError('Input path aliases cannot repeat within/across parents.')
        all_paths.update(paths)
        inputs[sample]={'frame_count':count,'width':width,'height':height,'frame_indices':tuple(row['frame_indices'])}
    seen,reference_paths,result=set(),set(),[]
    for row in reference_rows:
        if (not isinstance(row,Mapping) or not _REQUIRED_REFERENCE.issubset(row)
            or set(row)-(_REQUIRED_REFERENCE|_OPTIONAL_REFERENCE)):
            raise ValueError('Unexpected/missing evaluation reference fields.')
        sample=row['sample_id']
        if sample not in inputs or sample in seen:
            raise ValueError('References must uniquely match all test inputs.')
        seen.add(sample)
        metadata=inputs[sample]
        if (not isinstance(row['frame_indices'],list) or
            any(type(index)is not int for index in row['frame_indices']) or
            tuple(row['frame_indices'])!=metadata['frame_indices']):
            raise ValueError('Reference native frame indices must match input1..N exactly.')
        paths={}
        for key,parent in (('frame_mask_path','test_frame_mask'),('pixel_mask_path','test_pixel_mask')):
            value=row[key]
            if not isinstance(value,str):raise ValueError('NPY reference path must be a string.')
            path=Path(value)
            if (not path.is_absolute() or not path.is_file() or path.suffix.lower()!='.npy'
                or path.stem!=sample.removeprefix('test_') or path.parent.name!=parent):
                raise ValueError('Reference NPY basename/directory must match its official parent.')
            path=path.resolve()
            if path in reference_paths or path in all_paths:
                raise ValueError('Reference aliases cannot repeat or alias input files.')
            reference_paths.add(path)
            paths[key]=path
        result.append({'sample_id':sample,**metadata,**paths})
    if seen!=set(inputs):raise ValueError('Reference membership must cover the exact complete test input split.')
    return sorted(result,key=lambda row:row['sample_id'])


def _binary_native_array(path,shape):
    # mmap avoids retaining large pixel arrays when only frame labels are needed.
    # NumPy rejects object arrays with allow_pickle=False, including during mmap.
    try:
        with Path(path).open('rb') as stream:
            version=np.lib.format.read_magic(stream)
            readers={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}
            if version not in readers:raise ValueError('Unsupported NPY format version.')
            declared_shape,fortran_order,dtype=readers[version](stream,max_header_size=10000)
            header_bytes=stream.tell()
        if (declared_shape!=shape or fortran_order or dtype.kind not in 'bui' or dtype.hasobject
            or dtype.fields is not None or dtype.subdtype is not None
            or Path(path).stat().st_size!=header_bytes+math.prod(shape)*dtype.itemsize):
            raise ValueError('NPY header shape/dtype/order/payload size is not exact native C-order.')
        values=np.load(path,allow_pickle=False,mmap_mode='r')
    except Exception as error:
        raise ValueError('Cannot safely load numeric NPY reference: '+str(path)) from error
    if (not isinstance(values,np.ndarray) or values.shape!=shape or values.dtype.kind not in 'bui'
        or values.dtype.hasobject or values.dtype.fields is not None or not values.flags.c_contiguous):
        raise ValueError('NPY reference must have exact native shape, integer/Boolean dtype and C-order; no orientation inference.')
    # Validate one native frame at a time instead of a temporary whole-array mask.
    for frame in values:
        if not np.isin(frame,[0,1]).all():
            raise ValueError('NPY targets must contain only binary0/1; thresholding and255 encoding are forbidden.')
    return values


def load_evaluation_references(input_records,reference_rows,*,include_pixel_masks=False):
    """Explicitly unseal values only after a future scoring protocol is locked."""
    if type(include_pixel_masks)is not bool:raise ValueError('include_pixel_masks must be Boolean.')
    rows=validate_reference_mapping(input_records,reference_rows)
    results={}
    for row in rows:
        count=row['frame_count']
        frame=_binary_native_array(row['frame_mask_path'],(count,))
        pixels=_binary_native_array(row['pixel_mask_path'],(count,row['height'],row['width']))
        pixel_targets=np.asarray([bool(np.any(mask)) for mask in pixels],dtype=np.bool_)
        targets=np.array(frame,dtype=np.bool_,copy=True)
        if not np.array_equal(targets,pixel_targets):
            raise ValueError('Frame and native pixel targets disagree; evaluation stopped.')
        targets.setflags(write=False)
        retained=np.array(pixels,dtype=np.bool_,copy=True) if include_pixel_masks else None
        if retained is not None:retained.setflags(write=False)
        results[row['sample_id']]=EvaluationReference(row['sample_id'],row['frame_indices'],targets,
            row['width'],row['height'],retained)
    return results
