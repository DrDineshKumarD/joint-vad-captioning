"""Development-only aligned TEVAD data loader. Not approved for production training."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch

ROOT=Path(__import__('os').environ['TEVAD_RESEARCH_ROOT'])
POOL=ROOT/'reports/tevad_aligned_pool_20261201'
VISUAL=ROOT/'cache/rtfm_train_pooled_sanitized_v2_20261027/pooled_train.npy'
EXPECTED_INDEX='634a4fcd85522e00e0a1f09bfe7d4104964eb9983f07fb82b00f4c1d0bdeff4f'
EXPECTED_VISUAL='f444b207d845a4e90de35672d4e0a71437bceb5a2aeae9e519e903f29504c9d4'

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

class DevelopmentTrainingData:
    def __init__(self):
        path=POOL/'index.json'
        if sha256(path)!=EXPECTED_INDEX: raise RuntimeError('pooled feature index changed')
        index=json.loads(path.read_text())
        if index['status']!='PASS_ALIGNED_POOL_PENDING_INDEPENDENT_REVIEW': raise RuntimeError('pooled inputs not verified')
        if sha256(POOL/'text_train_pooled.npy')!=index['text_pool_sha256'] or sha256(VISUAL)!=EXPECTED_VISUAL: raise RuntimeError('pooled feature hash changed')
        self.text=np.load(POOL/'text_train_pooled.npy',mmap_mode='r',allow_pickle=False)
        self.visual=np.load(VISUAL,mmap_mode='r',allow_pickle=False)
        if self.text.dtype!=np.float32 or self.text.shape!=(1272,32,768) or self.visual.dtype!=np.float32 or self.visual.shape!=(1272,10,32,2048): raise RuntimeError('unexpected pooled feature geometry')
        self.rows=index['rows']; ids=[r['video_id'] for r in self.rows]
        if len(ids)!=1272 or len(set(ids))!=1272 or sorted(r['pooled_text_row0'] for r in self.rows)!=list(range(1272)) or sorted(r['pooled_visual_row0'] for r in self.rows)!=list(range(1272)): raise RuntimeError('duplicate or missing rows')
        self.classes={k:[i for i,r in enumerate(self.rows) if r['binary_label']==k] for k in (0,1)}
        if [len(self.classes[k]) for k in (0,1)]!=[625,647]: raise RuntimeError('invalid explicit labels')

    def read_batch(self, row_indices):
        if not row_indices: raise ValueError('empty batch')
        selected=[]
        for i in row_indices:
            if not isinstance(i,int) or i<0 or i>=len(self.rows): raise ValueError('invalid row')
            selected.append(self.rows[i])
        visual=np.stack([self.visual[r['pooled_visual_row0']] for r in selected])
        one=np.stack([self.text[r['pooled_text_row0']] for r in selected])
        text=np.repeat(one[:,None,:,:],10,axis=1)
        labels=np.array([r['binary_label'] for r in selected],dtype=np.float32)
        if not np.isfinite(visual).all() or not np.isfinite(text).all(): raise RuntimeError('non-finite input')
        return torch.from_numpy(visual),torch.from_numpy(text),torch.from_numpy(labels)
