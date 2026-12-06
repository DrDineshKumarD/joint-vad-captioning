"""TEVAD development-only model and validation components; not training-ready."""
import ast, hashlib, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__import__('os').environ['TEVAD_RESEARCH_ROOT'])
SOURCE=ROOT/'baselines/upstream/TEVAD/model.py'
INDEX=ROOT/'reports/tevad_feature_verification_20261201/verified_feature_index.json'
LABELS=ROOT/'reports/tevad_feature_verification_20261201/development_training_labels.json'
PINS={SOURCE:'9aede5e538b66f91068712110d14a6912c7b98c25117ce6a2e5f1fd6475ae986',INDEX:'6999f3c4c39b589a643c62db57c4dd08cafe980c128ed080885014b8806ec562',LABELS:'064a999f248565eae52fa1a58fc183ff7503269b7e4b40902e7bc29d5837e4d8'}

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def build_model():
    if digest(SOURCE)!=PINS[SOURCE]: raise RuntimeError('model source changed')
    tree=ast.parse(SOURCE.read_bytes())
    class DeviceCompatibility(ast.NodeTransformer):
        def __init__(self): self.defaults=0; self.cuda=0; self.zeros=0
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and isinstance(node.value.func.value,ast.Name) and node.value.func.value.id=='torch' and node.value.func.attr=='set_default_tensor_type':
                self.defaults+=1; return None
            return self.generic_visit(node)
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Attribute) and node.func.attr=='cuda' and not node.args and not node.keywords:
                self.cuda+=1; return node.func.value
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='torch' and node.func.attr=='zeros' and len(node.args)==1 and isinstance(node.args[0],ast.Constant) and node.args[0].value==0 and not node.keywords:
                self.zeros+=1; node.keywords.append(ast.keyword(arg='device',value=ast.Attribute(value=ast.Name(id='inputs',ctx=ast.Load()),attr='device',ctx=ast.Load())))
            return node
    transform=DeviceCompatibility(); tree=ast.fix_missing_locations(transform.visit(tree))
    if (transform.defaults,transform.cuda,transform.zeros)!=(1,2,2): raise RuntimeError('unexpected source compatibility changes')
    ns={}; exec(compile(tree,str(SOURCE),'exec'),ns)
    args=SimpleNamespace(fusion='concat',batch_size=32,feature_group='both',aggregate_text=True,feature_size=2048,emb_dim=768)
    return ns['Model'](args)

def guarded_forward(model,visual,text):
    if visual.ndim!=4 or text.ndim!=4 or visual.shape[:3]!=text.shape[:3] or visual.shape[-1]!=2048 or text.shape[-1]!=768 or visual.shape[2]<3: raise ValueError('incompatible or too-short feature sequences')
    if visual.dtype!=torch.float32 or text.dtype!=torch.float32 or visual.device!=text.device: raise ValueError('incompatible device or precision')
    if not torch.isfinite(visual).all() or not torch.isfinite(text).all(): raise ValueError('non-finite features')
    return model(visual,text)

class DevelopmentValidationData:
    def __init__(self):
        for p in (INDEX,LABELS):
            if digest(p)!=PINS[p]: raise RuntimeError('development index changed')
        feature=json.loads(INDEX.read_text())['rows']; labels=json.loads(LABELS.read_text())['rows']
        self.rows={r['video_id']:r for r in feature if r['split']=='val'}
        self.labels={r['video_id']:r['binary_label'] for r in labels if r['split']=='val'}
        if len(self.rows)!=318 or set(self.rows)!=set(self.labels) or sorted(self.labels.values())!=[0]*156+[1]*162: raise RuntimeError('invalid validation identities or labels')
    def read(self,video_id):
        row=self.rows[video_id]; vp=Path(row['visual_feature_path']); tp=Path(row['text_feature_path'])
        if digest(vp)!=row['visual_feature_sha256'] or digest(tp)!=row['text_feature_sha256']: raise RuntimeError('validation source changed')
        v=np.load(vp,allow_pickle=False)
        with np.load(tp,allow_pickle=False) as z: t=z['embeddings']; positions=z['snippet_index0']
        if v.dtype!=np.float32 or t.dtype!=np.float32 or v.ndim!=3 or t.ndim!=2 or v.shape[1:]!=(10,2048) or t.shape[1:]!=(768,) or len(v)!=len(t) or len(v)!=row['contexts'] or not np.array_equal(positions,np.arange(len(t))) or not np.isfinite(v).all() or not np.isfinite(t).all(): raise RuntimeError('validation features not aligned')
        return v,t,self.labels[video_id]

def validation_score(model,visual,text,device):
    if model.training: raise ValueError('validation requires evaluation mode')
    if visual.ndim!=3 or visual.shape[1:]!=(10,2048) or text.ndim!=2 or text.shape[1:]!=(768,) or len(visual)!=len(text) or len(visual)<3: raise ValueError('validation input misaligned')
    text_t=torch.from_numpy(np.array(text,copy=True)).to(device).unsqueeze(0).unsqueeze(0)
    scores=[]
    with torch.inference_mode():
        for crop in range(10):
            visual_t=torch.from_numpy(np.ascontiguousarray(visual[:,crop,:])).to(device).unsqueeze(0).unsqueeze(0)
            scores.append(guarded_forward(model,visual_t,text_t)[6])
        sequence=torch.stack(scores).mean(dim=0)
    return float(sequence.max().cpu())
