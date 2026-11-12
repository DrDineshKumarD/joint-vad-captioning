"""Command-line interface. Help/result inspection do not import GPU models."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .paths import PROJECT

def dump(value,output=None):
    text=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if output is None:print(text,end='')
    else:
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x') as f:f.write(text)

def verify_results():
    from .data import digest
    index=json.loads((PROJECT/'results/file_sha256.json').read_text())
    for name,expected in index.items():
        if digest(PROJECT/'results'/name)!=expected:raise ValueError('Saved result file changed: '+name)
    d=json.loads((PROJECT/'results/normalized_results.json').read_text())
    if len(d['metric_rows'])!=104 or len(d['contrast_rows'])!=32:raise ValueError('Incomplete saved aggregate inventory.')
    return {'status':'verified','metric_rows':104,'paired_contrast_rows':32,
        'seeds':d['seed_order'],'model_inference_or_metric_recomputation':False,
        'interpretation':'Existing mixed/adverse/uncertain study findings; no general caption-fusion or joint-over-single-task gain.'}

def main(argv=None):
    parser=argparse.ArgumentParser(description='Joint anomaly detection and caption generation: portable research tools.')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('verify-results',help='Verify and inspect saved aggregate results without data or model weights.')
    inspect=sub.add_parser('inspect-config',help='Print a paper-arm config without launching training.')
    inspect.add_argument('--seed',type=int,choices=[42,43,44],default=43);inspect.add_argument('--arm',choices=list('ABCD'),default='D')
    prep=sub.add_parser('prepare-data',help='Restore reviewed split memberships using locally acquired media/UCA text.')
    prep.add_argument('--data-root',type=Path,required=True);prep.add_argument('--uca-json-root',type=Path,required=True)
    prep.add_argument('--output',type=Path,default=Path('data/ucf_aligned_v1'))
    for name in ['train-warmup','train']:
        item=sub.add_parser(name,help='Run paper-configured warmups.' if name=='train-warmup' else 'Run one guarded four-arm joint experiment.')
        item.add_argument('--seed',type=int,choices=[42,43,44],required=True)
        item.add_argument('--split-root',type=Path,default=Path('data/ucf_aligned_v1'))
        item.add_argument('--output-root',type=Path,default=Path('runs'))
        item.add_argument('--device',choices=['cuda','cpu'],default='cuda')
        if name=='train':
            item.add_argument('--arm',choices=list('ABCD'),required=True)
            mode=item.add_mutually_exclusive_group(required=True)
            mode.add_argument('--initializer',type=Path);mode.add_argument('--resume',type=Path)
    predict=sub.add_parser('predict',help='Score sanitized videos with saved masks; sparse video or native dense source mode.')
    predict.add_argument('--checkpoint',type=Path,required=True);predict.add_argument('--inputs',type=Path,required=True)
    predict.add_argument('--output',type=Path,required=True);predict.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    predict.add_argument('--mode',choices=['sparse','dense'],default='sparse');predict.add_argument('--limit',type=int)
    for name in ['score','score-study']:
        score=sub.add_parser(name,help='Score a sealed dense source prediction set.' if name=='score' else 'Score all twelve sealed terminal source models with original conditional bootstrap.')
        score.add_argument('--predictions' if name=='score' else '--prediction-root',type=Path,required=True)
        score.add_argument('--annotations',type=Path,required=True);score.add_argument('--output',type=Path,required=True)
        if name=='score-study':score.add_argument('--split-root',type=Path,default=Path('data/ucf_aligned_v1'))
    args=parser.parse_args(argv)
    if args.command=='verify-results':dump(verify_results())
    elif args.command=='inspect-config':
        import yaml
        dump(yaml.safe_load((PROJECT/'configs/paper'/f's{args.seed}-{args.arm}.yaml').read_text()))
    elif args.command=='prepare-data':
        from .data import restore_split
        dump(restore_split(args.data_root,args.uca_json_root,args.output))
    elif args.command=='train-warmup':
        from .training import warmup
        dump({'selected_initializer':warmup(args.seed,args.split_root,args.output_root,args.device)})
    elif args.command=='train':
        from .training import train
        train(args.seed,args.arm,args.split_root,args.output_root,args.initializer,args.resume,args.device)
    elif args.command=='predict':
        from .inference import predict
        dump(predict(args.checkpoint,args.inputs,args.output,args.device,args.mode,args.limit))
    elif args.command=='score':
        from .scoring import point_metrics
        dump(point_metrics(args.predictions,args.annotations),args.output)
    elif args.command=='score-study':
        from .scoring import study_metrics
        dump(study_metrics(args.prediction_root,args.annotations,args.split_root),args.output)
    return 0

if __name__=='__main__':raise SystemExit(main())
