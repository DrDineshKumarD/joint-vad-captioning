#!/usr/bin/env python3
"""Check frozen TEVAD test predictions without reading reference labels."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__import__('os').environ['TEVAD_RESEARCH_ROOT'])
P = ROOT / 'reports/tevad_test_predictions_20261206'
F = ROOT / 'reports/tevad_test_feature_verification_20261206'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

job = json.loads((P / 'job.json').read_text())
assert job['status'] == 'completed_pending_verification' and not job['test_labels_read']
index_path = F / 'verified_feature_index.json'
assert sha(index_path) == json.loads((F / 'verification_report.json').read_text())['verified_feature_index_sha256']
rows = json.loads(index_path.read_text())['rows']
ids = {r['video_id'] for r in rows}
assert len(ids) == len(rows) == 290
assert ids == {p.stem for p in (P / 'videos').glob('*.npz')} == {p.stem for p in (P / 'videos').glob('*.json')}
records = []
for row in rows:
    vid, n = row['video_id'], row['contexts']
    file = P / 'videos' / (vid + '.npz')
    receipt = json.loads((P / 'videos' / (vid + '.json')).read_text())
    assert receipt['video_id'] == vid and receipt['contexts'] == n and receipt['seeds'] == [42, 43, 44]
    assert receipt['feature_index_sha256'] == sha(index_path)
    assert receipt['visual_feature_sha256'] == row['visual_feature_sha256']
    assert receipt['text_feature_sha256'] == row['text_feature_sha256']
    assert receipt['prediction_sha256'] == sha(file)
    with np.load(file, allow_pickle=False) as a:
        assert set(a.files) == {'scores', 'snippet_index0'}
        assert a['scores'].shape == (3, n) and a['scores'].dtype == np.float32
        assert np.isfinite(a['scores']).all() and (a['scores'] >= 0).all() and (a['scores'] <= 1).all()
        assert np.array_equal(a['snippet_index0'], np.arange(n))
    records.append({'video_id': vid, 'contexts': n, 'prediction_path': str(file), 'prediction_sha256': sha(file)})
assert sum(r['contexts'] for r in records) == 69634
out = P / 'verified_prediction_index.json'
assert not out.exists()
out.write_text(json.dumps({'status': 'PASS_PREDICTION_ARCHIVE_INTEGRITY_PENDING_INDEPENDENT_REVIEW',
    'videos': len(records), 'contexts': 69634, 'seeds': [42, 43, 44],
    'feature_index_sha256': sha(index_path), 'test_labels_read': False, 'rows': records}, indent=2) + '\n')
print(json.dumps({'status': 'PASS', 'videos': len(records), 'contexts': 69634, 'index_sha256': sha(out)}))
