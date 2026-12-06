"""Prototype TEVAD sampler and checkpoint components. Not approved for training."""
import copy,hashlib,os,random,uuid
from pathlib import Path
import numpy as np
import torch

class ClassStream:
    def __init__(self,rows,seed,batch=32):
        self.rows=list(rows); self.batch=batch
        if batch<=0 or len(set(self.rows))!=len(self.rows) or len(self.rows)<batch: raise ValueError('invalid stream')
        self.generator=torch.Generator(device='cpu').manual_seed(seed)
        self.order=torch.randperm(len(self.rows),generator=self.generator).tolist(); self.cursor=0; self.cycles=0
        self.identity=hashlib.sha256(repr((self.rows,self.batch)).encode()).hexdigest()
    def next(self):
        if self.cursor+self.batch>len(self.order):
            self.order=torch.randperm(len(self.rows),generator=self.generator).tolist(); self.cursor=0; self.cycles+=1
        result=[self.rows[i] for i in self.order[self.cursor:self.cursor+self.batch]]; self.cursor+=self.batch
        return result
    def state_dict(self):
        return {'identity':self.identity,'generator_state':self.generator.get_state().clone(),'order':self.order.copy(),'cursor':self.cursor,'cycles':self.cycles}
    def load_state_dict(self,state):
        order=list(state['order']); cursor=state['cursor']; cycles=state['cycles']
        if state['identity']!=self.identity or sorted(order)!=list(range(len(self.rows))) or not isinstance(cursor,int) or cursor<0 or cursor>len(order) or cursor%self.batch or not isinstance(cycles,int) or cycles<0: raise ValueError('invalid stream state')
        self.generator.set_state(state['generator_state'].clone()); self.order=order; self.cursor=cursor; self.cycles=cycles

def capture_rng():
    n=np.random.get_state()
    return {'torch_cpu':torch.get_rng_state().clone(),'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],'python':random.getstate(),'numpy':{'kind':n[0],'keys':torch.tensor(n[1].astype(np.int64)),'position':n[2],'has_gauss':n[3],'cached_gaussian':n[4]}}

def restore_rng(state):
    torch.set_rng_state(state['torch_cpu']); random.setstate(state['python'])
    n=state['numpy']; np.random.set_state((n['kind'],n['keys'].cpu().numpy().astype(np.uint32),n['position'],n['has_gauss'],n['cached_gaussian']))
    if state['torch_cuda']:
        if not torch.cuda.is_available() or torch.cuda.device_count()!=len(state['torch_cuda']): raise RuntimeError('CUDA RNG devices do not match checkpoint')
        torch.cuda.set_rng_state_all(state['torch_cuda'])

def make_state(model,optimizer,streams,step,pins):
    if not isinstance(step,int) or step<0 or not pins: raise ValueError('invalid checkpoint metadata')
    return {'schema':'tevad_checkpoint_prototype_v1','step':step,'pins':copy.deepcopy(pins),'model':copy.deepcopy(model.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict()),'streams':{k:v.state_dict() for k,v in streams.items()},'rng':capture_rng()}

def apply_state(state,model,optimizer,streams,pins):
    if state['schema']!='tevad_checkpoint_prototype_v1' or state['pins']!=pins or set(state['streams'])!=set(streams): raise ValueError('checkpoint identity mismatch')
    model.load_state_dict(state['model'],strict=True); optimizer.load_state_dict(state['optimizer'])
    for k,v in streams.items(): v.load_state_dict(state['streams'][k])
    restore_rng(state['rng']); return state['step']

def save_new(state,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    with open(tmp,'xb') as f:
        torch.save(state,f); f.flush(); os.fsync(f.fileno())
    # Reload restricted to tensors and simple values before publishing.
    torch.load(tmp,map_location='cpu',weights_only=True)
    os.link(tmp,path); os.unlink(tmp)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
