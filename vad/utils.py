from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path, _seen=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError('Configuration inheritance contains a cycle.')
    seen.add(path)
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a mapping.')
    parent = config.pop('extends', None)
    if parent:
        base = load_config(path.parent/parent, seen)
        def merge(old, new):
            for key,value in new.items():
                if isinstance(value,dict) and isinstance(old.get(key),dict):
                    merge(old[key],value)
                else:
                    old[key] = value
            return old
        config = merge(base, config)
    return config


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name, suffix='.tmp', dir=path.parent)
    os.close(handle)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def seed_everything(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    # Warn rather than silently rejecting an unsupported research operation.
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def capture_rng():
    np_state = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': [np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]],
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def select_device(requested):
    if requested == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Ask IT to repair the driver/boot image; then run scripts/check_environment.py --require-cuda. Use --device cpu only for a short explicit check.')
        return torch.device('cuda:0')
    if requested != 'cpu':
        raise ValueError('Device must be cuda or cpu.')
    torch.set_num_threads(4)
    return torch.device('cpu')


def amp_dtype(device, preference):
    if device.type != 'cuda' or preference == 'fp32':
        return None
    if preference == 'auto':
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if preference == 'bf16':
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 requested but not supported by the GPU.')
        return torch.bfloat16
    if preference == 'fp16':
        return torch.float16
    raise ValueError('Precision must be auto, fp32, fp16 or bf16.')


def autocast_context(device, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype or torch.float32, enabled=dtype is not None)


def clip_bag_logits(logits, topk_fraction):
    if logits.ndim != 2 or not 0 < topk_fraction <= 1:
        raise ValueError('MIL expects logits [videos, clips] and a fraction in (0,1].')
    count = max(1, int(np.ceil(logits.shape[1] * topk_fraction)))
    return logits.topk(count, dim=1).values.mean(dim=1)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1:
        raise ValueError('Unsupported research checkpoint format.')
    return checkpoint
