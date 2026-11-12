"""Portable path handling around the unchanged scientific training pipeline."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import runpy
import sys
import yaml

from .paths import PROJECT
SEEDS=(42,43,44)
MASKS={'A':{'semantic':False,'reconstruction':False},'B':{'semantic':False,'reconstruction':True},
       'C':{'semantic':True,'reconstruction':False},'D':{'semantic':True,'reconstruction':True}}

def configuration(seed,arm,split_root,output_root,warmup=False):
    if seed not in SEEDS or arm not in MASKS:raise ValueError('Choose paper seeds 42/43/44 and arms A/B/C/D.')
    path=PROJECT/'configs/train_v2.yaml' if warmup else PROJECT/'configs/paper'/f's{seed}-{arm}.yaml'
    config=yaml.safe_load(path.read_text())
    config['seed']=seed
    config['purpose']='research' if warmup else 'fusion_study'
    config['dataset']['split_root']=str(Path(split_root).expanduser().resolve())
    config['output_root']=str(Path(output_root).expanduser().resolve())
    config['experiment_protocol']=str(PROJECT/'docs/experiment_protocol.md')
    if warmup:config['model'].pop('fusion_mask',None)
    else:config['model']['fusion_mask']=copy.deepcopy(MASKS[arm])
    return config

def write_config(config,name):
    directory=Path(config['output_root'])/'runtime_configs';directory.mkdir(parents=True,exist_ok=True)
    path=directory/(name+'.yaml');text=yaml.safe_dump(config,sort_keys=False)
    if path.exists() and path.read_text()!=text:raise ValueError('Runtime config changed; choose a separate output root.')
    if not path.exists():path.write_text(text)
    return path

def warmup(seed,split_root,output_root,device='cuda'):
    from vad.train import main
    config=configuration(seed,'D',split_root,output_root,True)
    path=write_config(config,f'warmup-{seed}');run_name=f'warmup-{seed}'
    run=Path(config['output_root'])/run_name
    # Resume preserves selected normal warmup weights, RNG and source identity.
    main(['--config',str(path),'--stage','reconstruction','--run-name',run_name,'--device',device])
    main(['--config',str(path),'--stage','caption','--resume',str(run/'checkpoints/last.pt'),'--device',device])
    return str(run/'checkpoints/best_caption.pt')

def train(seed,arm,split_root,output_root,initializer=None,resume=None,device='cuda'):
    config=configuration(seed,arm,split_root,output_root)
    path=write_config(config,f's{seed}-{arm}')
    reference=configuration(seed,'D',split_root,output_root,True)
    reference_path=write_config(reference,f'reference-{seed}')
    env_keys={'JVC_REFERENCE_CONFIG':str(reference_path),'JVC_SPLIT_ROOT':str(Path(split_root).resolve())}
    previous={key:os.environ.get(key) for key in env_keys};old_argv=sys.argv[:]
    forwarded=['--config',str(path),'--device',device]
    if resume:forwarded+=['--resume',str(Path(resume).resolve())]
    elif initializer:forwarded+=['--init-checkpoint',str(Path(initializer).resolve()),'--run-name',f's{seed}-{arm}']
    else:raise ValueError('Joint training requires an initializer or an exact last.pt resume.')
    try:
        os.environ.update(env_keys)
        namespace=runpy.run_path(str(PROJECT/'scripts/train_fusion_study.py'),run_name='jvc_guarded_study')
        namespace['main'](forwarded)
    finally:
        sys.argv=old_argv
        for key,value in previous.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
