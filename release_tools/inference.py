"""Target-free sparse/dense source inference; original learned computations reused."""
from __future__ import annotations
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import numpy as np

FIELDS={'sample_id','video_path','video_bytes','decoded_frames','fps','duration_seconds'}

def file_hash(path):
    from .data import digest
    return digest(path)

def load_inputs(path):
    with Path(path).open() as stream:
        rows=[json.loads(line) for line in stream if line.strip()]
    seen=set()
    for row in rows:
        sid=row.get('sample_id','')
        if set(row)!=FIELDS:raise ValueError('Prediction input must contain only the six target-free fields; no labels/captions.')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',sid) or sid in ('.','..') or sid in seen:raise ValueError('Unsafe or duplicated sample ID.')
        seen.add(sid);video=Path(row['video_path'])
        if not video.is_file() or video.stat().st_size!=row['video_bytes']:raise ValueError('Missing or changed video: '+sid)
        if type(row['decoded_frames']) is not int or row['decoded_frames']<1:raise ValueError('Invalid audited frame count.')
    if not rows:raise ValueError('Empty prediction input.')
    return rows

def load_model(path,device):
    import torch
    from vad.utils import load_checkpoint,select_device,amp_dtype
    from vad.study_checkpoint import instantiate_frozen_model
    ckpt=load_checkpoint(path)
    if ckpt.get('purpose')!='fusion_study' or ckpt.get('stage')!='joint':
        raise ValueError('Use a joint-stage fusion_study checkpoint, preserving its explicit saved mask.')
    if ckpt.get('tokenizer',{}).get('fit_metadata',{}).get('fit_split')!='train':
        raise ValueError('Checkpoint vocabulary lacks training-only provenance.')
    actual=select_device(device)
    model=instantiate_frozen_model(ckpt,actual)
    return model,ckpt,actual,amp_dtype(actual,ckpt['config']['training'].get('precision','auto'))

def audit_timeline(path):
    import av
    from vad.ucf_dense_data_20261023 import build_timeline
    pts=[];num=[];den=[];present=[];durations=[];duration_present=[];widths=[];heights=[];hashes=[]
    with av.open(str(path)) as container:
        primary=[s for s in container.streams.video if not (s.disposition.value & 1024)]
        if len(primary)!=1 or primary[0].index!=container.streams.video[0].index:raise ValueError('Require one first footage stream.')
        stream=primary[0];stream.codec_context.thread_count=1
        origin=stream.start_time;time_base=Fraction(stream.time_base) if stream.time_base is not None else None
        for frame in container.decode(stream):
            if frame.is_corrupt:raise ValueError('Corrupt decoded frame.')
            present.append(frame.pts is not None);pts.append(frame.pts if frame.pts is not None else 0)
            base=Fraction(frame.time_base) if frame.time_base is not None else Fraction(0,1)
            num.append(base.numerator);den.append(base.denominator)
            value=frame.duration;duration_present.append(value is not None);durations.append(int(value or 0))
            widths.append(frame.width);heights.append(frame.height)
            rgb=frame.to_ndarray(format='rgb24');hashes.append(np.frombuffer(hashlib.sha256(rgb.tobytes(order='C')).digest(),dtype=np.uint8))
    timeline=build_timeline(pts,num,den,pts_present=present,durations=durations,
        duration_present=duration_present,stream_start_time=origin,stream_time_base=time_base)
    return timeline,np.stack(hashes),widths,heights

def predict(checkpoint,inputs,output,device='cuda',mode='sparse',limit=None):
    import torch
    from vad.utils import autocast_context
    rows=load_inputs(inputs)
    if limit is not None:
        if limit<1:raise ValueError('Limit must be positive.')
        rows=rows[:limit]
    output=Path(output).expanduser().resolve()
    if output.exists():raise FileExistsError('Choose a new prediction output directory.')
    model,ckpt,actual,dtype=load_model(checkpoint,device)
    checkpoint_sha=file_hash(checkpoint);input_sha=file_hash(inputs)
    output.mkdir(parents=True)
    index=[]
    with torch.inference_mode():
        for row in rows:
            sid=row['sample_id'];video_sha=file_hash(row['video_path'])
            if mode=='sparse':
                from vad.predict import predict_video
                result=predict_video(model,
                    __import__('vad.tokenizer',fromlist=['WordTokenizer']).WordTokenizer(ckpt['tokenizer']['vocabulary'],ckpt['tokenizer'].get('fit_metadata')),
                    row,ckpt['config'],actual,dtype,'bag')
                result['caption_interpretation']='Greedy caption output, not a validated explanation of the soft detector representation.'
                dest=output/(sid+'.json');dest.write_text(json.dumps(result,indent=2)+'\n')
                record={'sample_id':sid,'video_filename':Path(row['video_path']).name,'prediction_file':dest.name,
                    'sha256':file_hash(dest),'pooled_anomaly_score':result['pooled_anomaly_score']}
            elif mode=='dense':
                from vad.ucf_dense_data_20261023 import dense_windows,iter_verified_clips,overlap_mean_probabilities
                timeline,rgb_hashes,widths,heights=audit_timeline(row['video_path'])
                if len(timeline.pts)!=row['decoded_frames']:raise ValueError('Full decoded count differs from split metadata.')
                windows=dense_windows(timeline);prob=[]
                for item in iter_verified_clips(row['video_path'],timeline,windows,
                        rgb_sha256=rgb_hashes,widths=widths,heights=heights):
                    clip=item['video'].unsqueeze(0).to(actual)
                    with autocast_context(actual,dtype):
                        result=model.detection(model.encode(clip),clip)
                        value=result['fused_logits'].float().sigmoid()
                    prob.append(np.float32(value.item()))
                values,votes=overlap_mean_probabilities(len(timeline.pts),windows,np.asarray(prob,dtype=np.float32))
                dest=output/(sid+'.npz')
                np.savez(dest,native_frame_scores=values,native_votes=votes,window_probabilities=np.asarray(prob,dtype=np.float32))
                record={'sample_id':sid,'video_filename':Path(row['video_path']).name,'prediction_file':dest.name,
                    'sha256':file_hash(dest),'frame_count':len(values),'window_count':len(windows)}
            else:raise ValueError('Unknown scoring mode.')
            if file_hash(row['video_path'])!=video_sha:raise ValueError('Video changed during prediction.')
            record['video_sha256']=video_sha;index.append(record)
    if file_hash(checkpoint)!=checkpoint_sha or file_hash(inputs)!=input_sha:raise ValueError('Checkpoint/input changed during prediction.')
    sealed={'schema':'jvc_predictions_v1','complete':True,'mode':mode,'limit_requested':limit,
        'checkpoint_sha256':checkpoint_sha,'input_manifest_sha256':input_sha,
        'source_seed':ckpt['config']['seed'],'fusion_mask':ckpt['config']['model']['fusion_mask'],
        'checkpoint_epoch':ckpt['epoch_completed'],'checkpoint_global_step':ckpt['global_step'],
        'reference_labels_or_captions_read':False,'model_updates':False,'parents':index}
    (output/'COMPLETED.json').write_text(json.dumps(sealed,indent=2)+'\n')
    return {'parents':len(index),'mode':mode,'output':str(output),'complete':True}

def verified_receipt(directory):
    directory=Path(directory).resolve()
    receipt=json.loads((directory/'COMPLETED.json').read_text())
    if receipt.get('schema')!='jvc_predictions_v1' or receipt.get('complete') is not True or receipt.get('reference_labels_or_captions_read') is not False:
        raise ValueError('Require complete target-free prediction receipt.')
    if receipt.get('limit_requested') is not None:raise ValueError('Partial demo predictions cannot be reported as the full benchmark.')
    for row in receipt['parents']:
        path=(directory/row['prediction_file']).resolve()
        if not path.is_relative_to(directory) or file_hash(path)!=row['sha256']:raise ValueError('Sealed predictions changed.')
    return receipt
