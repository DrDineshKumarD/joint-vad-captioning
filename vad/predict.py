"""Score unlabeled videos using predicted semantics and generate clip captions."""
from __future__ import annotations

import argparse
import collections
import copy
import datetime
import json
import math
from pathlib import Path

import torch

from .data import DetectionBagDataset, decode_segment, read_jsonl
from .checkpoint_guards import require_unmasked_base_checkpoint
from .model import JointVADModel
from .tokenizer import WordTokenizer
from .utils import amp_dtype, autocast_context, clip_bag_logits, file_hash, load_checkpoint, select_device, write_json


def sliding_intervals(duration, window, stride):
    if duration <= 0 or window <= 0 or stride <= 0 or stride > window:
        raise ValueError('Positive duration/window required; stride must be positive and no larger than the window for complete coverage.')
    if duration <= window:
        return [(0.0,duration)]
    starts = [index*stride for index in range(int(math.floor((duration-window)/stride))+1)]
    last = duration-window
    if last-starts[-1] > 1e-6:
        starts.append(last)
    return [(s,min(duration,s+window)) for s in starts]


@torch.no_grad()
def predict_video(model, tokenizer, row, config, device, dtype, sampling, max_windows=None, caption_every_window=False):
    video_config = config['video']
    inference = config.get('inference',{})
    if sampling == 'sliding':
        intervals = sliding_intervals(float(row['duration_seconds']),float(inference.get('window_seconds',2)),
                                      float(inference.get('stride_seconds',2)))
        full_windows = len(intervals)
        if max_windows:
            intervals = intervals[:max_windows]
        clips = [None]*len(intervals)
    elif sampling == 'bag':
        bag = DetectionBagDataset([row],video_config,training=False,seed=int(config['seed']))[0]
        intervals = [tuple(v) for v in bag['clip_times'].tolist()]
        full_windows = len(intervals)
        if max_windows: intervals = intervals[:max_windows]
        clips = list(bag['video'][:len(intervals)])
    else:
        raise ValueError('Sampling must be sliding or bag.')
    outputs = []
    best_score,best_interval = -1.0,None
    batch_size = max(1,int(inference.get('clip_batch_size',1)))
    generated_limit = min(int(inference.get('max_caption_tokens',32)),model.max_caption_tokens-1)
    frames = int(video_config['frames'])
    size = int(video_config['size']) if isinstance(video_config['size'],int) else tuple(video_config['size'])
    for offset in range(0,len(intervals),batch_size):
        times = intervals[offset:offset+batch_size]
        selected = []
        for index,(start,end) in enumerate(times,offset):
            if clips[index] is None:
                selected.append(decode_segment(row['video_path'],start,end,frames,size)['video'])
            else:
                selected.append(clips[index])
        video = torch.stack(selected).to(device)
        with autocast_context(device,dtype):
            encoded = model.encode(video)
            result = model.detection(encoded,video)
            probabilities = result['fused_logits'].float().sigmoid()
            generated = model.generate(encoded,max_tokens=generated_limit) if caption_every_window else None
        for index,(start,end) in enumerate(times):
            score = float(probabilities[index])
            entry = {'start_seconds':start,'end_seconds':end,'anomaly_score':score,
                     'anomaly_logit':float(result['fused_logits'][index].float()),
                     'visual_only_score':float(result['visual_logits'][index].float().sigmoid()),
                     'reconstruction_mse':float(result['reconstruction_error'][index])}
            if generated is not None:
                entry['caption'] = tokenizer.decode(generated['token_ids'][index].cpu().tolist())
            outputs.append(entry)
            if score > best_score:
                best_score,best_interval = score,(start,end)
    if not outputs:
        raise ValueError('No windows sampled.')
    if not caption_every_window:
        best_video = decode_segment(row['video_path'],*best_interval,frames,size)['video'].unsqueeze(0).to(device)
        with autocast_context(device,dtype):
            best_caption = model.generate(model.encode(best_video),max_tokens=generated_limit)
        caption = tokenizer.decode(best_caption['token_ids'][0].cpu().tolist())
    else:
        caption = max(outputs,key=lambda x:x['anomaly_score'])['caption']
    logits = torch.tensor([[x['anomaly_logit'] for x in outputs]])
    pooled = float(clip_bag_logits(logits,float(config['training']['mil_topk_fraction'])).sigmoid())
    return {'sample_id':row['sample_id'],'video_path':row['video_path'],
            'duration_seconds':row['duration_seconds'],'sampling':sampling,
            'windows_available':full_windows,'windows_evaluated':len(outputs),
            'partial_video':len(outputs) < full_windows,
            'pooled_anomaly_score':pooled,'highest_scoring_clip_caption':caption,
            'highest_scoring_clip_interval':list(best_interval),'clips':outputs,
            'score_interpretation':'Uncalibrated anomaly score, not a guaranteed probability or alert threshold.',
            'caption_interpretation':'Greedy predicted explanation; fusion uses predicted soft token distributions, not this hard text or reference captions.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True,help='Sanitized inputs/val.jsonl, inputs/test.jsonl, or inputs/test_unique_content.jsonl.')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--sampling',choices=['sliding','bag'])
    parser.add_argument('--caption-every-window',action='store_true')
    parser.add_argument('--max-videos',type=int)
    parser.add_argument('--max-windows',type=int)
    parser.add_argument('--allow-smoke-checkpoint',action='store_true')
    args = parser.parse_args(argv)
    if any(x is not None and x < 1 for x in (args.max_videos,args.max_windows)):
        parser.error('Limits must be positive.')
    checkpoint = load_checkpoint(args.checkpoint)
    require_unmasked_base_checkpoint(checkpoint, 'Video prediction')
    device = select_device(args.device)
    if checkpoint['stage'] != 'joint':
        raise ValueError('Detection inference requires a joint-stage checkpoint; warmup classifiers are untrained.')
    if checkpoint.get('purpose') != 'research' and not args.allow_smoke_checkpoint:
        raise ValueError('This is a verification checkpoint. Use --allow-smoke-checkpoint only for code tests.')
    config = checkpoint['config']
    split_root = Path(config['dataset']['split_root']).resolve()
    allowed = {split_root/'inputs'/x for x in ['val.jsonl','test.jsonl','test_unique_content.jsonl']}
    if args.manifest.resolve() not in allowed:
        raise ValueError('Use a sanitized validation/test input manifest; reference labels/captions are forbidden inputs.')
    if file_hash(split_root/'package_hashes.json') != checkpoint['split_package_sha256']:
        raise ValueError('Current split package differs from training provenance.')
    expected_hashes = json.loads((split_root/'package_hashes.json').read_text())
    relative = str(args.manifest.resolve().relative_to(split_root))
    if file_hash(args.manifest) != expected_hashes[relative]:
        raise ValueError('Inference manifest changed from the reviewed split package.')
    rows = read_jsonl(args.manifest)
    fields = {'sample_id','video_path','video_bytes','decoded_frames','fps','duration_seconds'}
    if any(set(r) != fields for r in rows):
        raise ValueError('Inference inputs contain labels or unexpected fields.')
    for r in rows:
        if not Path(r['video_path']).is_file() or Path(r['video_path']).stat().st_size != r['video_bytes']:
            raise ValueError('Video path missing or byte size changed.')
    if args.max_videos: rows = rows[:args.max_videos]
    token_payload = checkpoint['tokenizer']
    tokenizer = WordTokenizer(token_payload['vocabulary'],token_payload['fit_metadata'])
    if tokenizer.fit_metadata.get('fit_split') != 'train':
        raise ValueError('Checkpoint vocabulary was not fitted on training captions.')
    model_config = copy.deepcopy(config['model'])
    model_config['weights'] = 'none'
    model = JointVADModel(model_config,tokenizer.vocab_size,tokenizer.pad_id,tokenizer.bos_id,tokenizer.eos_id).to(device)
    model.load_state_dict(checkpoint['model'],strict=True)
    model.eval()
    dtype = amp_dtype(device,config['training'].get('precision','auto'))
    sampling = args.sampling or config.get('inference',{}).get('sampling','sliding')
    if args.output.exists() or Path(str(args.output)+'.metadata.json').exists():
        raise FileExistsError('Prediction output already exists; choose a new output path.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix+'.tmp')
    try:
        with temporary.open('w') as stream:
            for index,row in enumerate(rows,1):
                result = predict_video(model,tokenizer,row,config,device,dtype,sampling,args.max_windows,
                                       args.caption_every_window or config.get('inference',{}).get('caption_every_window',False))
                stream.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')
                stream.flush()
                print(json.dumps({'completed_videos':index,'total_videos':len(rows),'sample_id':row['sample_id'],
                                  'pooled_anomaly_score':result['pooled_anomaly_score']}),flush=True)
        temporary.replace(args.output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    write_json(str(args.output)+'.metadata.json',{'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'checkpoint_sha256':file_hash(args.checkpoint),'checkpoint_purpose':checkpoint.get('purpose'),
                'manifest_sha256':file_hash(args.manifest),'sampling':sampling,'videos_predicted':len(rows),
                'partial_limit':bool(args.max_videos or args.max_windows),'device':str(device),
                'test_or_validation_reference_targets_used':False,'frame_level_metrics_computed':False,
                'window_scores_are_not_frame_benchmark_metrics':True})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

