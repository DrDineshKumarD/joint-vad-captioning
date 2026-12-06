#!/usr/bin/env python3
"""Generate aligned SimCSE features from verified TEVAD test captions."""
import argparse, hashlib, json, os, time, traceback, shutil
from datetime import datetime, timezone
from pathlib import Path
os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
ROOT=Path(__import__('os').environ['TEVAD_RESEARCH_ROOT']); ADMIT=ROOT/'reports/tevad_test_caption_verified_20261206'
TRIAL=ROOT/'reports/tevad_feature_alignment_20261111';OUT=ROOT/'reports/tevad_simcse_test_20261206'
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def put(p,d):
 t=p.with_name(p.name+f'.{os.getpid()}.tmp')
 with t.open('w') as f:json.dump(d,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def main(mode):
 import numpy as np, torch
 from transformers import AutoTokenizer,BertConfig,BertModel
 OUT.mkdir(exist_ok=True);torch.set_num_threads(4);torch.manual_seed(88);torch.use_deterministic_algorithms(True)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 verified=json.loads((ADMIT/'verification_report.json').read_text());index_path=ADMIT/'verified_caption_index.json'
 assert verified['status']=='PASS_COMBINED_CAPTION_INTEGRITY_PENDING_INDEPENDENT_REVIEW' and sha(index_path)==verified['verified_index_sha256']
 idx=json.loads(index_path.read_text());assert idx['counts']['videos']==290 and idx['counts']['contexts']==69634
 p=json.loads((TRIAL/'simcse_trial_protocol.json').read_text());review=json.loads((TRIAL/'independent_feature_results_review.json').read_text())
 assert review['status']=='PASS_BOUNDED_SIX_CONTEXT_FEATURE_RESULTS_ONLY'
 for path,digest in p['pins_sha256'].items():assert sha(path)==digest,path
 bundle=Path(p['official_bundle']['path']);tokenizer=AutoTokenizer.from_pretrained(str(bundle),local_files_only=True)
 assert tokenizer.model_max_length==512 and len(tokenizer)==30522 and tokenizer.do_lower_case
 config=BertConfig.from_pretrained(str(bundle),local_files_only=True);config._attn_implementation='eager';assert config.hidden_size==768 and config.layer_norm_eps==1e-12
 model=BertModel(config,add_pooling_layer=True).float().eval();state=torch.load(bundle/'pytorch_model.bin',map_location='cpu',weights_only=True)
 assert len(state)==200 and all(isinstance(v,torch.Tensor) and torch.isfinite(v).all() for v in state.values())
 legacy=state.pop('embeddings.position_ids');assert torch.equal(legacy,torch.arange(512,dtype=torch.int64).unsqueeze(0))
 target=model.state_dict();assert len(target)==199 and set(state)==set(target) and all(target[k].shape==state[k].shape and target[k].dtype==state[k].dtype for k in state)
 loaded=model.load_state_dict(state,strict=True);assert not loaded.missing_keys and not loaded.unexpected_keys
 assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items());del state,target
 free,_=torch.cuda.mem_get_info();assert free>=4*1024**3,'Insufficient GPU memory for bounded SimCSE run'
 model=model.cuda();device=torch.device('cuda:0')
 def embed(texts):
  inputs=tokenizer(texts,padding=True,truncation=True,return_tensors='pt');inputs={k:v.to(device) for k,v in inputs.items()}
  with torch.no_grad():out=model(**inputs,output_hidden_states=True,return_dict=True).pooler_output
  out=out.detach().cpu().numpy();assert out.shape==(len(texts),768) and out.dtype==np.float32 and np.isfinite(out).all();return out
 contexts=p['contexts'];dev_idx=json.loads((ROOT/'reports/tevad_combined_admission_20261201/verified_caption_index.json').read_text());rows={x['video_id']:x for x in dev_idx['rows']};texts=[]
 for c in contexts:
  d=Path(rows[c['video_id']]['output_root'])/'videos'/c['video_id'];found=None
  for file in sorted(d.glob('chunk_*/captions.jsonl')):
   for line in file.open():
    x=json.loads(line)
    if x['snippet_index0']==c['visual_snippet_index0']:found=x['caption'];break
   if found is not None:break
  assert found==c['caption'];texts.append(found)
 with np.load(TRIAL/'six_development_simcse_pooler_features.npz',allow_pickle=False) as f:reference=f['embeddings'].copy()
 actual=embed(texts);diff=float(np.max(np.abs(actual-reference)));assert diff<=p['batch_individual_absolute_tolerance'],f'GPU/CPU parity failed: {diff}'
 test={'status':'PASS_SIX_CAPTION_GPU_CPU_PARITY','checked_utc':now(),'contexts':6,'max_absolute_difference':diff,'tolerance':p['batch_individual_absolute_tolerance'],'index_sha256':sha(index_path),'runner_sha256':sha(__file__),'precision':'float32','pooling':'pooler_output','normalization':False,'test_data_accessed':True}
 put(OUT/'bounded_gpu_parity.json',test);print(json.dumps(test),flush=True)
 if mode=='smoke':return
 assert mode=='full';job={'status':'running','stage':'extract','pid':os.getpid(),'started_utc':now(),'videos_completed':0,'contexts_completed':0,'total_videos':290,'total_contexts':69634,'training_running':False,'test_scoring_running':False,'batch_size':16,'index_sha256':sha(index_path)};put(OUT/'job.json',job)
 records=[];outdir=OUT/'videos';outdir.mkdir(exist_ok=True)
 for row in idx['rows']:
  vid=row['video_id'];target=outdir/(vid+'.npz');receipt=outdir/(vid+'.json')
  if target.exists() or receipt.exists():
   assert target.exists() and receipt.exists();saved=json.loads(receipt.read_text());assert sha(target)==saved['feature_sha256'] and saved['completion_sha256']==row['completion_sha256'];job['videos_completed']+=1;job['contexts_completed']+=row['contexts'];continue
  root=Path(row['output_root'])/'videos'/vid;texts=[];indices=[]
  assert sha(root/'completion.json')==row['completion_sha256'],'Caption completion changed after verification'
  files=sorted(root.glob('chunk_*/captions.jsonl'));assert len(files)==len(row['chunk_manifest_sha256'])
  for f,expected_manifest in zip(files,row['chunk_manifest_sha256']):
   manifest=f.parent/'chunk_manifest.json';assert sha(manifest)==expected_manifest,'Caption manifest changed after verification'
   metadata=json.loads(manifest.read_text());assert sha(f)==metadata['files']['captions.jsonl']['sha256'],'Caption payload changed after verification'
   for line in f.open():
    x=json.loads(line);assert x['video_id']==vid and x['snippet_index0']==len(indices);indices.append(x['snippet_index0']);texts.append(x['caption'])
  assert len(texts)==row['contexts'];features=np.empty((len(texts),768),dtype=np.float32)
  for start in range(0,len(texts),16):
   free,_=torch.cuda.mem_get_info();assert free>=1024**3,'GPU memory safety stop'
   features[start:start+16]=embed(texts[start:start+16])
  assert shutil.disk_usage(OUT).free >= 12*1024**3, 'Insufficient disk space; stopping before output write'
  temp=outdir/(vid+'.npz.tmp')
  with temp.open('wb') as f:np.savez_compressed(f,embeddings=features,snippet_index0=np.asarray(indices,dtype=np.int64));f.flush();os.fsync(f.fileno())
  os.replace(temp,target)
  receipt_data={'video_id':vid,'split':row['split'],'contexts':len(texts),'feature_sha256':sha(target),'completion_sha256':row['completion_sha256'],'protocol_sha256':row['protocol_sha256'],'support_sha256':row['support_sha256'],'visual_feature_sha256':row['visual_feature_sha256'],'dtype':'float32','dimension':768}
  put(receipt,receipt_data);records.append(receipt_data)
  job.update(updated_utc=now(),video_id=vid,videos_completed=job['videos_completed']+1,contexts_completed=job['contexts_completed']+len(texts));put(OUT/'job.json',job)
  print(json.dumps({k:job[k] for k in ('updated_utc','video_id','videos_completed','contexts_completed')}),flush=True)
 assert job['contexts_completed']==69634 and job['videos_completed']==290
 put(OUT/'production_report.json',{'status':'FEATURES_GENERATED_PENDING_INDEPENDENT_ADMISSION','completed_utc':now(),'videos':290,'contexts':69634,'index_sha256':sha(index_path),'runner_sha256':sha(__file__),'caption_quality_evaluated':False,'test_scoring_performed':False,'detector_training_performed':False})
 job.update(status='completed_pending_independent_admission',stage='finished',updated_utc=now());put(OUT/'job.json',job)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('smoke','full'),required=True);a=parser.parse_args()
 try:main(a.mode)
 except Exception as e:
  OUT.mkdir(exist_ok=True);put(OUT/('failure_'+a.mode+'.json'),{'status':'FAILED_CLOSED','updated_utc':now(),'error':repr(e),'traceback':traceback.format_exc()})
  job_path=OUT/'job.json'
  if a.mode=='full' and job_path.exists():
   job=json.loads(job_path.read_text());job.update(status='failed_closed',stage='stopped',updated_utc=now(),error=repr(e));put(job_path,job)
  raise
