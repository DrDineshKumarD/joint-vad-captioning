"""Isolated I3D preflight helpers; no test data, detector fitting or scoring.

The author model is imported unchanged. Direct native RGB deliberately avoids
the author's unspecified FFmpeg JPEG intermediate and is a distinct pipeline.
"""
from __future__ import annotations

import hashlib
import importlib.util
import pickle
import re
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parents[1] / 'baselines/upstream/I3D_Feature_Extraction_resnet/resnet.py'
MODEL_SHA256 = '8116bbacbee938f813bd0fc856b0f4ab2629b373892aa04ccb4b22584f15d508'
CAFFE2_SHA256 = '323c433bea1fe6153693b760948673b4613a48bf35198ebfabcc2645cc23d338'
CROP_NAMES = ('top_left', 'top_right', 'center', 'bottom_left', 'bottom_right',
              'flip_top_left', 'flip_top_right', 'flip_center', 'flip_bottom_left', 'flip_bottom_right')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def new_model():
    if sha256(MODEL_PATH) != MODEL_SHA256:
        raise ValueError('Pinned author model changed')
    spec = importlib.util.spec_from_file_location('i3d_author_preflight_20261024', MODEL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.I3Res50(num_classes=400, use_nl=False)


class NumpyDataUnpickler(pickle.Unpickler):
    """Only the three NumPy globals found in the pinned Caffe2 artifact."""
    def find_class(self, module, name):
        allowed = {
            ('numpy', 'dtype'): np.dtype,
            ('numpy', 'ndarray'): np.ndarray,
            ('numpy.core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Unapproved data type {module}.{name}')
        return allowed[module, name]


def read_pinned_blobs(path):
    if sha256(path) != CAFFE2_SHA256:
        raise ValueError('Generic pretrained artifact hash mismatch')
    with Path(path).open('rb') as f:
        obj = NumpyDataUnpickler(f, encoding='latin1').load()
    if not isinstance(obj, dict) or not isinstance(obj.get('blobs'), dict):
        raise ValueError('Expected Caffe2 blobs dictionary')
    return obj['blobs']


def build_key_map(blobs):
    # Preserve the pinned author's Caffe2 renaming, against the actual no-NL model.
    names = {'conv1.weight': 'conv1_w', 'bn1.weight': 'res_conv1_bn_s',
             'bn1.bias': 'res_conv1_bn_b', 'bn1.running_mean': 'res_conv1_bn_rm',
             'bn1.running_var': 'res_conv1_bn_riv', 'fc.weight': 'pred_w', 'fc.bias': 'pred_b'}
    suffixes = {'b': 'bias', 'w': 'weight', 's': 'weight', 'rm': 'running_mean', 'riv': 'running_var'}
    for key in blobs:
        if 'momentum' in key:
            continue
        conv = re.fullmatch(r'res(\d+)_(\d+)_branch2([abc])_(.+)', key)
        down = re.fullmatch(r'res(\d+)_(\d+)_branch1_(.+)', key)
        if conv:
            layer, block, letter, _ = conv.groups()
            name = 'bn' if 'bn_' in key else 'conv'
            new = f'layer{int(layer)-1}.{int(block)}.{name}{"abc".index(letter)+1}.{suffixes[key.split("_")[-1]]}'
        elif down:
            layer, block, _ = down.groups()
            index = 0 if key.endswith('_w') else 1
            new = f'layer{int(layer)-1}.{int(block)}.downsample.{index}.{suffixes[key.split("_")[-1]]}'
        else:
            continue
        if new in names and names[new] != key:
            raise ValueError(f'Duplicate destination tensor {new}')
        names[new] = key
    return names


def convert_blobs(blobs, expected_state):
    keymap = build_key_map(blobs)
    state, used, counters = {}, set(), []
    for name, target in expected_state.items():
        if name.endswith('.num_batches_tracked'):
            if target.dtype != torch.int64 or target.shape != torch.Size([]):
                raise ValueError('Unexpected BN counter shape/type')
            state[name] = torch.zeros_like(target)
            counters.append(name)
            continue
        source = keymap.get(name)
        if source is None or source not in blobs:
            raise ValueError(f'Missing pretrained tensor: {name}')
        value = blobs[source]
        if not isinstance(value, np.ndarray) or value.dtype != np.float32:
            raise ValueError(f'Expected float32 array: {source}')
        if value.shape != tuple(target.shape) or target.dtype != torch.float32:
            raise ValueError(f'Pretrained shape/type mismatch: {source} -> {name}')
        if not np.isfinite(value).all():
            raise ValueError(f'Nonfinite pretrained tensor: {source}')
        state[name] = torch.from_numpy(value.copy())
        used.add(source)
    momentum = sorted(k for k in blobs if 'momentum' in k)
    metadata = {}
    if 'lr' in blobs:
        value = blobs['lr']
        if not isinstance(value, np.ndarray) or value.shape != () or value.dtype != np.float32 or not np.isfinite(value) or value < 0:
            raise ValueError('Invalid scalar optimizer learning-rate metadata')
        metadata['lr'] = float(value)
    if 'model_iter' in blobs:
        value = blobs['model_iter']
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError('Invalid optimizer iteration metadata')
        metadata['model_iter'] = int(value)
    remaining = sorted(set(blobs) - used - set(momentum) - set(metadata))
    if remaining:
        raise ValueError(f'Unexplained non-momentum blobs: {remaining}')
    return state, {'mapped_tensor_count': len(used), 'bn_counter_count': len(counters),
                   'bn_counter_names': counters, 'discarded_momentum_blobs': momentum,
                   'discarded_optimizer_metadata': metadata,
                   'unused_non_momentum_blobs': remaining,
                   'tensor_key_map': {k: keymap[k] for k in state if k not in counters}}


def resize_normalize_frames(frames):
    if not frames:
        raise ValueError('No RGB frames')
    result = []
    for rgb in frames:
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('Expected uint8 HWC RGB')
        im = Image.fromarray(rgb).resize((340, 256), Image.Resampling.LANCZOS)
        # Author load_frame uses float64 arithmetic before final GPU.float().
        value = np.asarray(im).astype(float)
        result.append(value * 2 / 255 - 1)
    return np.stack(result)


def ten_crops(data):
    if data.ndim != 4 or data.shape[1:] != (256, 340, 3) or data.dtype != np.float64:
        raise ValueError('Expected normalized float64 T x256x340x3')
    if not np.isfinite(data).all() or data.min() < -1 or data.max() > 1:
        raise ValueError('Invalid normalized values')
    all_crops = []
    for source in (data, data[:, :, ::-1, :]):
        for ys, xs in ((slice(0, 224), slice(0, 224)),
                       (slice(0, 224), slice(-224, None)),
                       (slice(16, 240), slice(58, 282)),
                       (slice(-224, None), slice(0, 224)),
                       (slice(-224, None), slice(-224, None))):
            all_crops.append(source[:, ys, xs, :].transpose(3, 0, 1, 2))
    return np.ascontiguousarray(np.stack(all_crops), dtype=np.float32)


def complete_snippet_support(frame_count):
    if isinstance(frame_count, bool) or not isinstance(frame_count, Integral) or frame_count <= 0:
        raise ValueError('Expected positive native frame count')
    n = int(frame_count)
    return {'complete_snippets': n // 16, 'covered_prefix_stop0': n // 16 * 16,
            'uncovered_tail_frames': n % 16,
            'scope': 'author complete-chunk accounting only; no full-native tail decision made'}
