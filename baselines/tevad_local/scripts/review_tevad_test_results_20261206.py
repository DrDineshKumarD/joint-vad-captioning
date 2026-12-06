#!/usr/bin/env python3
"""Recompute two prediction videos and independently replay frame metrics."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__import__('os').environ['TEVAD_RESEARCH_ROOT'])
sys.path.insert(0, str(ROOT / 'vad'))
from tevad_model_validation_20261201 import build_model, guarded_forward

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

P = ROOT / 'reports/tevad_test_predictions_20261206'
F = ROOT / 'reports/tevad_test_feature_verification_20261206'
prediction_index = P / 'verified_prediction_index.json'
assert sha(prediction_index) == 'b5159b93feb795aea8d4666549a01ae6bc91a3c71ec25e018798d02c1a973ce4'
index = json.loads(prediction_index.read_text())
features = json.loads((F / 'verified_feature_index.json').read_text())
features_by_id = {x['video_id']: x for x in features['rows']}
prediction_by_id = {x['video_id']: x for x in index['rows']}
design = json.loads((F / 'test_scoring_design_prespecified.json').read_text())
assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4 * 1024**3
torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ids = ['Abuse028_x264', max(features['rows'], key=lambda x: x['contexts'])['video_id']]
max_diff = 0.0
for i, seed in enumerate(('42', '43', '44')):
    info = design['checkpoint_records']['primary_terminal'][seed]
    assert sha(info['checkpoint']) == info['sha256']
    model = build_model().cuda().eval()
    model.load_state_dict(torch.load(info['checkpoint'], map_location='cpu', weights_only=False)['model'], strict=True)
    with torch.inference_mode():
        for vid in ids:
            row = features_by_id[vid]
            assert sha(row['visual_feature_path']) == row['visual_feature_sha256']
            assert sha(row['text_feature_path']) == row['text_feature_sha256']
            visual = np.load(row['visual_feature_path'], mmap_mode='r', allow_pickle=False)
            with np.load(row['text_feature_path'], allow_pickle=False) as f:
                text = f['embeddings'].copy()
            t = torch.from_numpy(text).cuda()[None, None]
            total = np.zeros(row['contexts'], np.float64)
            for crop in range(10):
                v = torch.from_numpy(np.ascontiguousarray(visual[:, crop, :])).cuda()[None, None]
                total += guarded_forward(model, v, t)[6][0, :, 0].cpu().numpy()
            with np.load(prediction_by_id[vid]['prediction_path'], allow_pickle=False) as f:
                expected = f['scores'][i].copy()
            max_diff = max(max_diff, float(np.max(np.abs(expected - (total / 10).astype(np.float32)))))
    del model
assert max_diff <= 1e-6

reference = ROOT / 'reports/ucf_dense_test_20261023/results/reference_labels.npz'
prior = json.loads((reference.parent / 'results.json').read_text())
assert sha(reference) == prior['reference_labels_sha256']
manifest = json.loads((ROOT / 'reports/tevad_test_caption_extraction_20261205/full_test_inputs_label_free.json').read_text())
rows = {r['video_id']: r for r in manifest['rows']}
assert set(rows) == set(prediction_by_id)
labels, scores = [], [[], [], []]
with np.load(reference, allow_pickle=False) as refs:
    assert set(refs.files) == {r['sample_id'] for r in rows.values()}
    for r in index['rows']:
        row = rows[r['video_id']]; n = row['native_frame_count']
        y = refs[row['sample_id']]; assert y.shape == (n,)
        labels.append(y)
        with np.load(r['prediction_path'], allow_pickle=False) as f:
            x = np.repeat(f['scores'], 16, axis=1)[:, :n]
            for i in range(3): scores[i].append(x[i])
y = np.concatenate(labels).astype(bool); positives = int(y.sum()); negatives = len(y)-positives
assert len(y) == 1111808 and positives == 84338
saved = json.loads((P / 'terminal_test_metrics_20261206.json').read_text())
replay = []
for i, seed in enumerate((42, 43, 44)):
    x = np.concatenate(scores[i]); ranks = rankdata(x, method='average')
    auc = (ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    order = np.argsort(-x, kind='stable'); sorted_x = x[order]; sorted_y = y[order]
    endpoints = np.r_[np.flatnonzero(sorted_x[1:] != sorted_x[:-1]), len(x)-1]
    tp = np.cumsum(sorted_y, dtype=np.int64)[endpoints]
    ap = np.sum((tp / (endpoints + 1)) * np.diff(np.r_[0, tp])) / positives
    expected = saved['per_seed'][i]
    assert expected['seed'] == seed and abs(auc-expected['roc_auc']) < 1e-10
    assert abs(ap-expected['average_precision']) < 1e-10
    replay.append({'seed': seed, 'roc_auc': float(auc), 'average_precision': float(ap)})
view = prior['statistics']['views']['official_290']
assert view['native_frames'] == len(y) and view['anomalous_frames'] == positives
report = {'status': 'PASS_COMPUTATIONAL_REPLAY_NOT_INDEPENDENT_HUMAN_REVIEW',
          'test_videos': 290, 'test_frames': len(y), 'anomalous_frames': positives,
          'same_reference_labels_sha256': sha(reference), 'prediction_replay_videos': ids,
          'prediction_replay_seeds': [42, 43, 44], 'prediction_max_abs_difference': max_diff,
          'prediction_replay_uses_same_model_implementation': True,
          'metric_replay': replay, 'metric_replay_methods': 'rank-based ROC-AUC and tie-grouped average precision',
          'limitations': ['No independent human review', 'Same model implementation used for prediction replay',
                          'Test set was previously examined', 'Different architectures and training settings',
                          'Seed 43 used a different training environment', 'Caption weight source not authenticated by original author']}
path = P / 'computational_review_20261206.json'
assert not path.exists()
path.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report), flush=True)
