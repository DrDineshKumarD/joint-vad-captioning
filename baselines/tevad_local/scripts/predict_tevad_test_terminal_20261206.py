#!/usr/bin/env python3
"""Label-free predictions from frozen terminal TEVAD models on test features."""
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__import__('os').environ['TEVAD_RESEARCH_ROOT'])
OUT = ROOT / 'reports/tevad_test_predictions_20261206'
FEATURES = ROOT / 'reports/tevad_test_feature_verification_20261206'
sys.path.insert(0, str(ROOT / 'vad'))
from tevad_model_validation_20261201 import build_model, guarded_forward

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def put(path, value):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def now():
    return datetime.now(timezone.utc).isoformat()

def main():
    OUT.mkdir(exist_ok=True)
    index_path = FEATURES / 'verified_feature_index.json'
    verified = json.loads((FEATURES / 'verification_report.json').read_text())
    design_path = FEATURES / 'test_scoring_design_prespecified.json'
    assert sha(design_path) == 'b2e58ea40c480537a5c814656d99a2c2a884c54f1de0465ff05243e378b1f05b'
    assert sha(index_path) == verified['verified_feature_index_sha256']
    index = json.loads(index_path.read_text()); design = json.loads(design_path.read_text())
    assert index['counts']['videos'] == 290 and index['counts']['contexts'] == 69634
    assert json.loads((FEATURES / 'longest_video_resource_preflight.json').read_text())['status'] == 'PASS_LONGEST_VIDEO_ONE_CROP_RESOURCE_PREFLIGHT'
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4 * 1024**3
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    models = []
    for seed in ('42', '43', '44'):
        record = design['checkpoint_records']['primary_terminal'][seed]
        assert sha(record['checkpoint']) == record['sha256'] and record['step'] == 15000
        model = build_model().cuda().eval()
        state = torch.load(record['checkpoint'], map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'], strict=True)
        models.append(model); del state
    outdir = OUT / 'videos'; outdir.mkdir(exist_ok=True)
    job = {'status': 'running', 'started_utc': now(), 'videos_completed': 0,
           'contexts_completed': 0, 'total_videos': 290, 'total_contexts': 69634,
           'test_labels_read': False, 'metrics_calculated': False}
    put(OUT / 'job.json', job)
    for row in index['rows']:
        vid = row['video_id']; n = row['contexts']
        target = outdir / (vid + '.npz'); receipt = outdir / (vid + '.json')
        assert not target.exists() and not receipt.exists(), 'Existing prediction: stop rather than overwrite'
        assert shutil.disk_usage(OUT).free >= 12 * 1024**3, 'Insufficient free disk space'
        assert sha(row['visual_feature_path']) == row['visual_feature_sha256']
        assert sha(row['text_feature_path']) == row['text_feature_sha256']
        visual = np.load(row['visual_feature_path'], mmap_mode='r', allow_pickle=False)
        with np.load(row['text_feature_path'], allow_pickle=False) as f:
            text = f['embeddings'].copy(); positions = f['snippet_index0'].copy()
        assert visual.shape == (n, 10, 2048) and text.shape == (n, 768)
        assert np.array_equal(positions, np.arange(n))
        text_gpu = torch.from_numpy(text).cuda()[None, None]
        predictions = np.empty((3, n), dtype=np.float32)
        with torch.inference_mode():
            for i, model in enumerate(models):
                total = np.zeros(n, dtype=np.float64)
                for crop in range(10):
                    v = torch.from_numpy(np.ascontiguousarray(visual[:, crop, :])).cuda()[None, None]
                    result = guarded_forward(model, v, text_gpu)[6]
                    assert result.shape == (1, n, 1) and bool(torch.isfinite(result).all())
                    total += result[0, :, 0].cpu().numpy(); del v, result
                predictions[i] = total / 10
        assert np.isfinite(predictions).all() and (predictions >= 0).all() and (predictions <= 1).all()
        tmp = target.with_name(target.name + '.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f, scores=predictions, snippet_index0=positions)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, target)
        put(receipt, {'video_id': vid, 'contexts': n, 'seeds': [42, 43, 44],
                      'feature_index_sha256': sha(index_path), 'prediction_sha256': sha(target),
                      'visual_feature_sha256': row['visual_feature_sha256'],
                      'text_feature_sha256': row['text_feature_sha256']})
        job.update(updated_utc=now(), video_id=vid,
                   videos_completed=job['videos_completed'] + 1,
                   contexts_completed=job['contexts_completed'] + n)
        put(OUT / 'job.json', job)
        print(json.dumps(job), flush=True)
    assert job['videos_completed'] == 290 and job['contexts_completed'] == 69634
    job.update(status='completed_pending_verification', updated_utc=now())
    put(OUT / 'job.json', job)

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        OUT.mkdir(exist_ok=True)
        put(OUT / 'failure.json', {'status': 'failed', 'error': repr(e), 'traceback': traceback.format_exc()})
        raise
