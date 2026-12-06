#!/usr/bin/env python3
"""Score the verified frozen terminal TEVAD predictions on native UCF frames."""
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__import__('os').environ['TEVAD_RESEARCH_ROOT'])
P = ROOT / 'reports/tevad_test_predictions_20261206'
F = ROOT / 'reports/tevad_test_feature_verification_20261206'
R = ROOT / 'reports/ucf_dense_test_20261023/results/reference_labels.npz'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

pred_index = P / 'verified_prediction_index.json'
assert sha(pred_index) == 'b5159b93feb795aea8d4666549a01ae6bc91a3c71ec25e018798d02c1a973ce4'
assert sha(F / 'test_scoring_design_prespecified.json') == 'b2e58ea40c480537a5c814656d99a2c2a884c54f1de0465ff05243e378b1f05b'
assert sha(R) == '1325c21d649b3b35c408e405a72ea3000109b90a2a79bccc30e53aaecaacb2bb'
pred = json.loads(pred_index.read_text())
assert pred['status'] == 'PASS_PREDICTION_ARCHIVE_INTEGRITY_PENDING_INDEPENDENT_REVIEW'
manifest = json.loads((ROOT / 'reports/tevad_test_caption_extraction_20261205/full_test_inputs_label_free.json').read_text())
rows = {x['video_id']: x for x in manifest['rows']}
assert len(rows) == len(pred['rows']) == 290
labels = []
all_scores = [[], [], []]
with np.load(R, allow_pickle=False) as reference:
    assert set(reference.files) == {r['sample_id'] for r in rows.values()}
    for entry in pred['rows']:
        row = rows[entry['video_id']]; n = row['native_frame_count']
        labels_for_video = reference[row['sample_id']]
        assert labels_for_video.shape == (n,) and np.isin(labels_for_video, (0, 1)).all()
        assert sha(entry['prediction_path']) == entry['prediction_sha256']
        with np.load(entry['prediction_path'], allow_pickle=False) as result:
            probabilities = result['scores']
            assert probabilities.shape == (3, row['native_snippet_count'])
            assert np.array_equal(result['snippet_index0'], np.arange(row['native_snippet_count']))
            projected = np.repeat(probabilities, 16, axis=1)[:, :n]
            assert projected.shape == (3, n)
            for i in range(3):
                all_scores[i].append(projected[i])
        labels.append(labels_for_video)
labels = np.concatenate(labels)
assert len(labels) == 1111808 and int(labels.sum()) == 84338
results = []
for seed, chunks in zip((42, 43, 44), all_scores):
    scores = np.concatenate(chunks)
    assert scores.shape == labels.shape and np.isfinite(scores).all()
    results.append({'seed': seed, 'roc_auc': float(roc_auc_score(labels, scores)),
                    'average_precision': float(average_precision_score(labels, scores))})
summary = {}
for metric in ('roc_auc', 'average_precision'):
    values = np.array([r[metric] for r in results])
    summary[metric] = {'mean': float(values.mean()), 'sample_sd': float(values.std(ddof=1))}
out = P / 'terminal_test_metrics_20261206.json'
assert not out.exists()
out.write_text(json.dumps({'status': 'COMPUTED_PENDING_INDEPENDENT_REVIEW',
    'videos': 290, 'frames': len(labels), 'anomalous_frames': int(labels.sum()),
    'prediction_index_sha256': sha(pred_index), 'reference_labels_sha256': sha(R),
    'frame_projection': 'repeat each native snippet probability over its 16-frame support, trim final support',
    'per_seed': results, 'summary': summary, 'seed43_training_environment_differs': True,
    'test_previously_examined': True, 'caption_checkpoint_original_author_checksum_verified': False}, indent=2) + '\n')
print(json.dumps({'per_seed': results, 'summary': summary, 'frames': len(labels)}))
