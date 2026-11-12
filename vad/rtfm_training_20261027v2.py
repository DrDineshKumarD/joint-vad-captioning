"""Isolated RTFM training and full-context validation on admitted development data.

The upstream model is imported unchanged. Only device handling, explicit labels,
sampling state, and validation orchestration live here. No raw video, caption,
test feature, or temporal anomaly-reference input is accepted.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def pin(reference):
    path = Path(reference['path'])
    require(path.is_absolute() and sha(path) == reference['sha256'], f'Artifact changed: {path}')
    return path


def read_json(reference):
    path = pin(reference)
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == reference['sha256'], 'JSON changed during read')
    return json.loads(payload)


def configure(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_upstream(reference):
    path = pin(reference)
    spec = importlib.util.spec_from_file_location('_frozen_rtfm_model_20261027', path)
    module = importlib.util.module_from_spec(spec)
    old = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    pin(reference)
    return module


def state_sha(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        a = value.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def objective(outputs, normal_labels, anomaly_labels):
    """Author train.py objective, including flattened cross-video smoothness."""
    score_a, score_n, feature_a, feature_n = outputs[:4]
    scores = outputs[6]
    b = len(normal_labels)
    require(b == len(anomaly_labels) and b > 0, 'Balanced class batches required')
    require(scores.shape == (2 * b, 32, 1), 'Full 32-bin balanced training scores required')
    require(bool((normal_labels == 0).all()) and bool((anomaly_labels == 1).all()), 'Explicit class labels disagree')
    abnormal = scores.reshape(b * 32 * 2, -1).squeeze()[b * 32:]
    sparse = 0.008 * torch.mean(torch.norm(abnormal, dim=0))
    shifted = torch.zeros_like(abnormal)
    shifted[:-1] = abnormal[1:]
    shifted[-1] = abnormal[-1]
    smooth = 0.0008 * torch.sum((shifted - abnormal) ** 2)
    labels = torch.cat((normal_labels, anomaly_labels)).to(score_n.device)
    classification = torch.nn.functional.binary_cross_entropy(torch.cat((score_n, score_a)).squeeze(), labels)
    abnormal_distance = torch.abs(100 - torch.norm(torch.mean(feature_a, dim=1), p=2, dim=1))
    normal_distance = torch.norm(torch.mean(feature_n, dim=1), p=2, dim=1)
    magnitude = 0.0001 * torch.mean((abnormal_distance + normal_distance) ** 2)
    return {'total': classification + magnitude + smooth + sparse,
            'classification': classification, 'magnitude': magnitude,
            'sparsity': sparse, 'smoothness': smooth}


class ClassStream:
    """Independent shuffled, drop-last class stream with explicit resumable state."""
    def __init__(self, length, seed, batch_size=32):
        require(length >= batch_size > 0, 'Not enough class parents for a complete batch')
        self.length, self.batch_size = length, batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.permutation = torch.empty(0, dtype=torch.int64)
        self.cursor, self.cycles = 0, 0

    def next(self):
        if self.cursor + self.batch_size > len(self.permutation):
            self.permutation = torch.randperm(self.length, generator=self.generator)
            self.cursor = 0
            self.cycles += 1
        value = self.permutation[self.cursor:self.cursor + self.batch_size].tolist()
        self.cursor += self.batch_size
        return value

    def state_dict(self):
        return {'length': self.length, 'batch_size': self.batch_size,
                'generator': self.generator.get_state(), 'permutation': self.permutation.clone(),
                'cursor': self.cursor, 'cycles': self.cycles}

    def load_state_dict(self, state):
        require(state['length'] == self.length and state['batch_size'] == self.batch_size, 'Sampler dimensions changed')
        p = state['permutation']
        require(p.dtype == torch.int64 and (len(p) == 0 or sorted(p.tolist()) == list(range(self.length))), 'Invalid sampler permutation')
        require(type(state['cursor']) is int and 0 <= state['cursor'] <= len(p), 'Invalid sampler cursor')
        self.generator.set_state(state['generator'])
        self.permutation, self.cursor, self.cycles = p.clone(), state['cursor'], state['cycles']


def batch(dataset, stream):
    examples = [dataset[index] for index in stream.next()]
    return torch.stack([x[0] for x in examples]), torch.stack([x[1] for x in examples])


def update(model, optimizer, normals, anomalies, normal_stream, anomaly_stream, device):
    model.train()
    nx, ny = batch(normals, normal_stream)
    ax, ay = batch(anomalies, anomaly_stream)
    inputs = torch.cat((nx, ax)).to(device)
    optimizer.zero_grad(set_to_none=True)
    terms = objective(model(inputs), ny, ay)
    require(all(bool(torch.isfinite(v)) for v in terms.values()), 'Nonfinite training loss')
    terms['total'].backward()
    require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()), 'Nonfinite gradient')
    optimizer.step()
    return {key: float(value.detach().cpu()) for key, value in terms.items()}


@torch.no_grad()
def serial_scores(model, features, device):
    """Dense probabilities only; serialize crops while retaining the entire T."""
    require(not model.training, 'Validation requires eval mode')
    require(features.ndim == 3 and features.shape[1:] == (10, 2048) and features.dtype == np.float32, 'Invalid native validation feature shape')
    result = np.zeros(len(features), dtype=np.float32)
    for crop in range(10):
        x = torch.from_numpy(np.array(features[:, crop, :], dtype=np.float32, order='C', copy=True))[None].to(device)
        x = model.drop_out(model.Aggregate(x))
        x = model.drop_out(model.relu(model.fc1(x)))
        x = model.drop_out(model.relu(model.fc2(x)))
        value = model.sigmoid(model.fc3(x))[0, :, 0].cpu().numpy()
        require(np.isfinite(value).all(), 'Nonfinite validation probabilities')
        result += value
    result /= np.float32(10)
    require(np.isfinite(result).all() and np.all((result >= 0) & (result <= 1)), 'Invalid averaged probabilities')
    return result


def parity(model, features, device, lengths=(32, 128)):
    """Compare learned-state dense score path, with no auxiliary-output claims."""
    model.eval()
    before = state_sha(model)
    results = []
    for length in lengths:
        x = np.array(features[:min(length, len(features))], copy=True, order='C')
        require(len(x) >= 3, 'At least three snippets needed for author auxiliary topk')
        with torch.no_grad():
            upstream = model(torch.from_numpy(x.transpose(1, 0, 2).copy())[None].to(device))[6][0, :, 0].cpu().numpy()
        actual = serial_scores(model, x, device)
        require(np.allclose(actual, upstream, rtol=1e-4, atol=1e-5), 'Dense score crop serialization parity failed')
        results.append({'snippets': len(x), 'maximum_absolute_error': float(np.max(np.abs(actual - upstream)))})
    require(state_sha(model) == before, 'Inference changed model state')
    return results


def stat_key(path):
    s = Path(path).stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


class ValidationBank:
    """Validate bytes once, then stat-guard reads; hash all dependencies at close."""
    def __init__(self, manifest_ref):
        from vad.rtfm_pooled_training_20261027v2 import load_development_metadata
        from vad.rtfm_development_data_20261024 import _support
        manifest, mapping, provenance = load_development_metadata(manifest_ref['path'], manifest_ref['sha256'])
        self.rows, self.pins = [], {}
        self.manifest_ref = manifest_ref
        for row in manifest['entries']:
            if row['split'] != 'val':
                continue
            record = read_json(row['record'])
            require(all(record[k] == row[k] for k in ('video_id', 'split', 'binary_label', 'content_group')), 'Validation record identity differs')
            audit = read_json(record['native_audit'])
            n, t = _support(row['support'], record, audit)
            require(record['feature_path'] == row['feature']['path'] and record['feature_sha256'] == row['feature']['sha256'], 'Validation feature binding differs')
            a = np.load(pin(row['feature']), mmap_mode='r', allow_pickle=False)
            require(a.dtype == np.float32 and a.shape == (t, 10, 2048), 'Validation feature shape differs')
            for offset in range(0, t, 256):
                require(np.isfinite(a[offset:offset + 256]).all(), 'Nonfinite validation features')
            del a
            entry = dict(row, snippets=t, native_frame_count=n, stat=stat_key(row['feature']['path']))
            self.rows.append(entry)
            for r in (row['record'], row['feature'], row['support'], record['native_audit'], audit['timeline_npz']):
                self.pins[r['path']] = r['sha256']
        require(len(self.rows) == 318 and sum(r['binary_label'] == 0 for r in self.rows) == 156 and sum(r['binary_label'] == 1 for r in self.rows) == 162, 'Full validation membership/class counts required')

    def read(self, row):
        require(stat_key(row['feature']['path']) == row['stat'], 'Validation input changed after admission')
        a = np.load(row['feature']['path'], mmap_mode='r', allow_pickle=False)
        require(a.shape == (row['snippets'], 10, 2048) and a.dtype == np.float32, 'Validation shape changed')
        return a

    def final_closure(self):
        pin(self.manifest_ref)
        for path, digest in self.pins.items():
            pin({'path': path, 'sha256': digest})


def validate(model, bank, device, *, metrics=True, progress=None):
    model.eval()
    before = state_sha(model)
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = [v.clone() for v in torch.cuda.get_rng_state_all()]
    rows = []
    for entry in bank.rows:
        if progress is not None:
            progress(entry['video_id'],len(rows))
        features = bank.read(entry)
        scores = serial_scores(model, features, device)
        require(stat_key(entry['feature']['path']) == entry['stat'], 'Validation input changed during read')
        rows.append({'video_id': entry['video_id'], 'binary_label': entry['binary_label'],
                     'snippets': len(scores), 'video_score': float(np.max(scores))})
        del features
    require(state_sha(model) == before, 'Validation changed model state')
    require(torch.equal(torch.get_rng_state(), cpu_rng) and
            all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),cuda_rng)), 'Validation changed training RNG')
    result = {'parents': len(rows), 'state_unchanged': True}
    if metrics:
        from sklearn.metrics import roc_auc_score, average_precision_score
        y = [r['binary_label'] for r in rows]; s = [r['video_score'] for r in rows]
        result.update({'video_ROC_AUC': float(roc_auc_score(y, s)), 'video_AP': float(average_precision_score(y, s)), 'predictions': rows})
    return result


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}
