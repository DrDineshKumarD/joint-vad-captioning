#!/usr/bin/env python3
"""Development-only TEVAD runner: validation selection, no test access."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,hashlib,importlib.util,json,random,time,uuid,shutil
from pathlib import Path
import numpy as np,torch
from sklearn.metrics import roc_auc_score,average_precision_score
ROOT=Path(__import__('os').environ['TEVAD_RESEARCH_ROOT'])
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def cpu(x):
 if torch.is_tensor(x):return x.detach().cpu().clone()
 if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
 if isinstance(x,list):return [cpu(v) for v in x]
 if isinstance(x,tuple):return tuple(cpu(v) for v in x)
 return x
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--steps',type=int,required=True);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--checkpoint-every',type=int,default=500);ap.add_argument('--validation-every',type=int,default=500);ap.add_argument('--diagnostic-validation-per-class',type=int,default=0);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
 if min(a.steps,a.checkpoint_every,a.validation_every)<1 or a.diagnostic_validation_per_class<0:raise ValueError('invalid settings')
 if a.validation_every%a.checkpoint_every:raise ValueError('each validation must have a checkpoint')
 out=Path(a.output).resolve();allowed=(ROOT/'reports').resolve()
 if not out.is_relative_to(allowed):raise ValueError('output must be in reports')
 if a.resume:
  if not out.is_dir():raise ValueError('missing run directory')
 else:out.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(4);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
 if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<10*1024**3:raise RuntimeError('GPU unavailable or insufficient free memory')
 paths=[ROOT/'vad/tevad_training_data_20261201.py',ROOT/'vad/tevad_model_validation_20261201.py',ROOT/'vad/tevad_training_step_20261201.py',ROOT/'vad/tevad_resume_components_20261201.py']
 data_m,model_m,step_m,resume=[load(n,p) for n,p in zip(('data','model','step','resume'),paths)]
 pins={str(p):sha(p) for p in paths};pins['runner']=sha(Path(__file__));pins['model_source']=sha(model_m.SOURCE);pins['feature_index']=sha(model_m.INDEX);pins['labels']=sha(model_m.LABELS)
 pins['config']={'seed':a.seed,'steps':a.steps,'checkpoint_every':a.checkpoint_every,'validation_every':a.validation_every,'diagnostic_validation_per_class':a.diagnostic_validation_per_class,'optimizer':'Adam lr=0.001 weight_decay=0.005','torch':str(torch.__version__),'numpy':np.__version__,'validation':'video-level ROC-AUC on development validation; max temporal score and mean across 10 crops; AP secondary','selection':'final checkpoint primary; highest validation ROC-AUC secondary; earliest checkpoint on ties','test_access':False}
 data=data_m.DevelopmentTrainingData();val=model_m.DevelopmentValidationData();model=model_m.build_model().cuda().train();opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.005,foreach=False)
 streams={'normal':resume.ClassStream(data.classes[0],a.seed+1),'anomaly':resume.ClassStream(data.classes[1],a.seed+2)}
 start=0
 if a.resume:
  candidates=sorted(out.glob('checkpoint_*.pt'))
  if not candidates:raise RuntimeError('no checkpoint to resume')
  state=torch.load(candidates[-1],map_location='cpu',weights_only=True);start=resume.apply_state(state,model,opt,streams,pins)
 else:
  with (out/'protocol.json').open('x') as f:json.dump(pins,f,indent=2);f.write('\n')
 ids=sorted(val.rows)
 if a.diagnostic_validation_per_class:ids=sum(([x for x in ids if val.labels[x]==label][:a.diagnostic_validation_per_class] for label in (0,1)),[])
 if len(set(val.labels[x] for x in ids))!=2:raise RuntimeError('validation requires both classes')
 def validation(step):
  model.eval();scores=[];labels=[]
  for vid in ids:
   v,t,y=val.read(vid);scores.append(model_m.validation_score(model,v,t,torch.device('cuda:0')));labels.append(y)
  result={'step':step,'videos':len(ids),'roc_auc':float(roc_auc_score(labels,scores)),'average_precision':float(average_precision_score(labels,scores)),'diagnostic_subset':bool(a.diagnostic_validation_per_class)}
  dest=out/f'validation_{step:06d}.json'
  if dest.exists():
   if json.loads(dest.read_text())!=result:raise RuntimeError('existing validation result differs on resume')
  else:
   tmp=out/f'.validation_{step:06d}_{uuid.uuid4().hex}.tmp'
   with tmp.open('x') as f:json.dump(result,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
   os.link(tmp,dest);os.unlink(tmp)
  model.train();return result
 def update_selection():
  eligible=[]
  for p in sorted(out.glob('validation_*.json')):
   r=json.loads(p.read_text()); cp=out/f"checkpoint_{r['step']:06d}.pt"
   if cp.is_file():eligible.append(r)
  if not eligible:return
  best=min(eligible,key=lambda r:(-r['roc_auc'],r['step']))
  result={'secondary_best_validation_step':best['step'],'secondary_best_validation_roc_auc':best['roc_auc'],'checkpoint':f"checkpoint_{best['step']:06d}.pt",'diagnostic_subset':bool(a.diagnostic_validation_per_class),'primary_terminal_checkpoint':f'checkpoint_{a.steps:06d}.pt','test_accessed':False}
  temp=out/f'.selection_{uuid.uuid4().hex}.tmp'
  with temp.open('x') as f:json.dump(result,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
  os.replace(temp,out/'selection.json')
 update_selection()
 for i in range(start+1,a.steps+1):
  losses=step_m.train_update(model,opt,data.read_batch(streams['normal'].next()),data.read_batch(streams['anomaly'].next()),torch.device('cuda:0'))
  if i%a.validation_every==0 or i==a.steps:
   rec=validation(i);print(json.dumps({'validation':rec}),flush=True)
  if i%a.checkpoint_every==0 or i==a.steps:
   if shutil.disk_usage(out).free < 12*1024**3:raise RuntimeError('disk safety threshold reached before checkpoint')
   state=cpu(resume.make_state(model,opt,streams,i,pins));resume.save_new(state,out/f'checkpoint_{i:06d}.pt');del state
   update_selection()
  print(json.dumps({'step':i,'loss':losses['loss']}),flush=True)
 print(json.dumps({'status':'FINISHED','steps':a.steps,'validation_metrics_are_diagnostic':bool(a.diagnostic_validation_per_class),'test_accessed':False}),flush=True)
if __name__=='__main__':main()
