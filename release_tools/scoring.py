"""Score only after all target-free prediction payloads have been sealed."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .inference import verified_receipt,file_hash

def reference_arrays(annotation_path,parents):
    from vad.ucf_dense_references_20261023 import parse_annotation_text,project_intervals,AUTHOR_POLICY,SOURCE_SHA256
    if file_hash(annotation_path)!=SOURCE_SHA256:
        raise ValueError('Official UCF annotation bytes differ from the recorded study source.')
    if len(parents)!=290:raise ValueError('The full source benchmark requires all 290 official test videos.')
    records=parse_annotation_text(Path(annotation_path).read_text(),[r['video_filename'] for r in parents])
    labels={}
    for parent in parents:
        row=records[parent['video_filename']]
        projection=project_intervals(row,parent['frame_count'],policy=AUTHOR_POLICY)
        values=np.zeros(parent['frame_count'],dtype=np.uint8)
        for interval in projection['effective_intervals']:
            if interval is not None:values[interval[0]-1:interval[1]]=1
        labels[parent['sample_id']]=values
    return labels

def read_scores(directory,receipt):
    if receipt['mode']!='dense':raise ValueError('Dense frame scoring requires dense predictions, not sparse video scores.')
    scores={}
    for row in receipt['parents']:
        with np.load(Path(directory)/row['prediction_file'],allow_pickle=False) as archive:
            values=archive['native_frame_scores']
            if values.dtype!=np.float64 or values.shape!=(row['frame_count'],) or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
                raise ValueError('Invalid native prediction vector.')
            scores[row['sample_id']]=values.copy()
    return scores

def point_metrics(predictions,annotations):
    from sklearn.metrics import roc_auc_score,average_precision_score
    receipt=verified_receipt(predictions)
    scores=read_scores(predictions,receipt)
    # Labels enter only after the complete payload has passed its hashes/shape checks.
    labels=reference_arrays(annotations,receipt['parents'])
    order=[r['sample_id'] for r in receipt['parents']]
    y=np.concatenate([labels[s] for s in order]);p=np.concatenate([scores[s] for s in order])
    return {'schema':'jvc_dense_point_metrics_v1','parents':len(order),'frames':len(y),
        'frame_roc_auc':float(roc_auc_score(y,p)),
        'frame_average_precision':float(average_precision_score(y,p)),
        'seed':receipt['source_seed'],'fusion_mask':receipt['fusion_mask'],
        'checkpoint_epoch':receipt['checkpoint_epoch'],'checkpoint_global_step':receipt['checkpoint_global_step'],
        'source_test_previously_observed':True,'confidence_interval_computed':False,
        'reference_policy':'author_1based_inclusive_support_intersection',
        'reference_labels_loaded_after_complete_prediction_checks':True}

def study_metrics(prediction_root,annotations,split_root):
    from vad.ucf_dense_metrics_20261023 import evaluate_models
    from .training import MASKS
    root=Path(prediction_root);receipts={};predictions={};parents=None
    # Verify all twelve full terminal predictions before opening any references.
    for seed in (42,43,44):
        for arm in 'ABCD':
            model=f's{seed}-{arm}';directory=root/model;receipt=verified_receipt(directory)
            if receipt['source_seed']!=seed or receipt['fusion_mask']!=MASKS[arm]:raise ValueError('Checkpoint seed/mask mismatch: '+model)
            if receipt['checkpoint_epoch']!=10 or receipt['checkpoint_global_step']!=1590:raise ValueError('Primary scoring requires terminal epoch 10 / update 1590: '+model)
            current=[{k:r[k] for k in ['sample_id','video_filename','frame_count']} for r in receipt['parents']]
            if parents is not None and current!=parents:raise ValueError('Prediction memberships/order differ between arms.')
            parents=current;receipts[model]=receipt;predictions[model]=read_scores(directory,receipt)
    split=Path(split_root)
    assignments={r['sample_id']:r for r in map(json.loads,(split/'assignments/all_videos.jsonl').read_text().splitlines())}
    expected=list(map(json.loads,(split/'inputs/test.jsonl').read_text().splitlines()))
    if [r['sample_id'] for r in expected]!=[r['sample_id'] for r in parents]:raise ValueError('Predictions do not match the complete official split order.')
    unique={json.loads(line)['sample_id'] for line in (split/'inputs/test_unique_content.jsonl').read_text().splitlines()}
    groups={r['sample_id']:assignments[r['sample_id']]['content_group'] for r in parents}
    labels=reference_arrays(annotations,parents)
    records=[{'sample_id':r['sample_id'],'frame_count':r['frame_count']} for r in parents]
    result=evaluate_models(records,predictions,labels,unique,groups)
    result['release_prediction_receipts']={k:file_hash(root/k/'COMPLETED.json') for k in receipts}
    result['protocol_note']='Protocol-consistent rerun; relocated data and newly trained weights are not promised to reproduce archived scores bitwise.'
    return result
