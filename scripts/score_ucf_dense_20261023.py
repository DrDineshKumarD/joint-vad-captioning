#!/usr/bin/env python3
"""Score complete fixed12 UCF native streams after an authenticated CPU replay.

Actual temporal targets are opened once, only after the entire ordered archive
closure, validation witnesses and independent prediction-audit chronology pass.
Previously observed UCF outcomes and prior structural interval access are fully
disclosed. This caller never fits a threshold, model, normalization or smoothing.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
from vad.ucf_dense_metrics_20261023 import (MODEL_IDS,VIEWS,BOOTSTRAP_REPLICATES,BOOTSTRAP_SEED,
    canonical_data,evaluate_models)
from vad.ucf_dense_references_20261023 import load_frame_references

PAYLOAD_FIELDS={'fused_logits','visual_logits','reconstruction_error','probabilities','native_frame_scores','native_votes'}
RAW_FIELDS=('fused_logits','visual_logits','reconstruction_error','probabilities')


def now(): return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()


def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result: raise ValueError('Duplicate JSON key: '+key)
        result[key]=value
    return result


def read(path):
    def invalid(value): raise ValueError('Nonfinite JSON literal: '+value)
    return json.loads(Path(path).read_text(),object_pairs_hook=_unique,parse_constant=invalid)


def put(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')


def verified(path,expected,pins):
    path=Path(path)
    if (not path.is_absolute() or path.is_symlink() or not path.is_file() or path.resolve()!=path
            or not isinstance(expected,str) or len(expected)!=64 or file_hash(path)!=expected):
        raise ValueError('Sealed scoring byte identity differs: '+str(path))
    if str(path) in pins and pins[str(path)]!=expected: raise ValueError('Conflicting evidence identity.')
    pins[str(path)]=expected
    return path


def fields(record,expected,message):
    if not isinstance(record,dict) or any(record.get(k)!=v or
            (type(v) in (bool,int) and type(record.get(k)) is not type(v)) for k,v in expected.items()):
        raise ValueError(message)


def timestamp(value):
    if not isinstance(value,str): raise ValueError('Require timezone-aware chronology strings.')
    result=datetime.fromisoformat(value)
    if result.tzinfo is None: raise ValueError('Naive chronology is forbidden.')
    return result


def validate_chronology(start,plan,witness,test_start,seal,audit_start,audit_end,current):
    times=list(map(timestamp,(start,plan,witness,test_start,seal,audit_start,audit_end,current)))
    if not (times[0]<=times[1]<=times[2]<times[3]<=times[4]<=times[5]<=times[6]<=times[7]):
        raise ValueError('Witness, test seal and independent audit chronology differs.')
    return times


def load_npz(path,digest,pins):
    verified(path,digest,pins)
    with np.load(path,allow_pickle=False) as saved:
        return {key:saved[key] for key in saved.files}


def verify_native_archive(arrays,prepared,n,w):
    """Require complete native order, votes and unchanged exact probability means."""
    if type(n) is not int or type(w) is not int or n<1 or w<1 or set(arrays)!=PAYLOAD_FIELDS:
        raise ValueError('Native archive schema/count differs.')
    for key in RAW_FIELDS:
        value=arrays[key]
        if value.dtype!=np.float32 or value.shape!=(w,) or not np.isfinite(value).all():
            raise ValueError('Raw window predictions must be complete finite float32 vectors.')
    if np.any(arrays['reconstruction_error']<0) or np.any((arrays['probabilities']<0)|(arrays['probabilities']>1)):
        raise ValueError('Invalid window probability or reconstruction error.')
    required={'native_ordinal0':(np.int64,(n,)),'native_support_votes':(np.int32,(n,)),
        'native_support_start0':(np.int64,(w,)),'native_support_stop0':(np.int64,(w,))}
    for key,(dtype,shape) in required.items():
        if key not in prepared or prepared[key].dtype!=dtype or prepared[key].shape!=shape:
            raise ValueError('Prepared native coverage schema differs.')
    if not np.array_equal(prepared['native_ordinal0'],np.arange(n,dtype=np.int64)):
        raise ValueError('Native ordinal coverage/order changed.')
    scores,votes=arrays['native_frame_scores'],arrays['native_votes']
    if (scores.dtype!=np.float64 or scores.shape!=(n,) or not np.isfinite(scores).all()
            or np.any((scores<0)|(scores>1)) or votes.dtype!=np.int32 or votes.shape!=(n,)
            or np.any(votes<=0) or not np.array_equal(votes,prepared['native_support_votes'])):
        raise ValueError('Every native frame requires a finite probability and its complete positive vote count.')
    total=np.zeros(n,np.float64);count=np.zeros(n,np.int32)
    for left,right,probability in zip(prepared['native_support_start0'],prepared['native_support_stop0'],arrays['probabilities'],strict=True):
        if not 0<=left<right<=n: raise ValueError('Invalid native support boundary.')
        total[left:right]+=float(probability);count[left:right]+=1
    replay=total/count if np.all(count>0) else None
    if (replay is None or not np.array_equal(count,votes)
            or not np.array_equal(scores.view(np.uint64),replay.view(np.uint64))):
        raise ValueError('Complete bit-exact native probability replay failed.')
    return scores


def validate_independent_receipt(audit,manifest_path,manifest_sha,registry_path,registry_sha,
                                 tasks,required_pins,windows):
    fields(audit,{'schema':'ucf_dense_prediction_audit_v1','purpose':'independent_ucf_dense_complete_prediction_replay',
        'status':'completed','passed':True,'execution_manifest':str(manifest_path),'execution_manifest_sha256':manifest_sha,
        'prediction_registry':str(registry_path),'prediction_registry_sha256':registry_sha,
        'model_count':12,'parents_per_model':290,'native_frames_per_model':1111808,'windows_per_model':windows,
        'complete_archive_replay':True,'actual_reference_values_accessed':False,'model_inference_performed':False,'GPU_used':False},
        'A complete independently replayed exact twelve-model prediction seal is required.')
    entries=audit.get('models')
    if not isinstance(entries,list) or [item.get('id') for item in entries]!=list(MODEL_IDS):
        raise ValueError('Independent replay omitted or reordered a fixed model.')
    for task,item in zip(tasks,entries,strict=True):
        fields(item,{'id':task['id'],'parents':290,'native_frames':1111808,'windows':windows,
            'bitexact_native_replay':True,'checkpoint_sha256':task['checkpoint_sha256'],
            'model_state_before':task['model_state_sha256'],'model_state_after':task['model_state_sha256']},
            'Independent replay has incomplete coverage or altered fixed model identity.')
    closure=audit.get('artifact_sha256')
    if not isinstance(closure,dict) or any(closure.get(path)!=sha for path,sha in required_pins.items()):
        raise ValueError('Independent replay must bind every consumed archive and prediction seal.')
    fields(audit.get('chronology'),{'all_test_predictions_sealed_before_audit':True,
        'validation_witness_complete_before_first_test_forward':True},'Independent audit chronology did not pass.')
    return closure


def validate_raw_seal(before,after,baseline,current_stat):
    expected={key:baseline[key] for key in ('sha256','bytes','mtime_ns')}
    expected.update({'device':current_stat.st_dev,'inode':current_stat.st_ino})
    if before!=expected or after!=expected:
        raise ValueError('Parent raw before/after identity differs from fixed source and current inode.')


def validate_seal(execution_manifest_path,prediction_registry_path,prediction_audit_path):
    from vad.ucf_dense_execution_20261023 import read_dense_execution,STATISTICS
    execution_manifest_path=Path(execution_manifest_path).resolve()
    manifest,source,protocol=read_dense_execution(execution_manifest_path)
    pins={str(execution_manifest_path):file_hash(execution_manifest_path)}
    for path,sha in manifest['evidence_sha256'].items(): verified(path,sha,pins)
    tasks=source['models']
    if [task['id'] for task in tasks]!=list(MODEL_IDS) or manifest['statistics']!=STATISTICS:
        raise ValueError('Fixed model/statistics execution contract changed.')
    parents=[entry for entry in protocol['parents'] if entry['split']=='test']
    official=[entry['sample_id'] for entry in parents]
    source_rows=[json.loads(line) for line in Path(source['input_paths']['test']).read_text().splitlines() if line.strip()]
    views=protocol['test_content_views'];canonical=views['canonical_test_sample_ids']
    if (len(parents)!=290 or official!=[row['sample_id'] for row in source_rows]
            or official!=views['official_test_sample_ids'] or len(canonical)!=289
            or views['content_groups']!=source['content_groups']):
        raise ValueError('The exact original290/289 membership/order must remain unchanged.')
    registry_path=Path(prediction_registry_path).resolve();registry_sha=file_hash(registry_path)
    verified(registry_path,registry_sha,pins);registry=read(registry_path)
    directory=registry_path.parent;windows=sum(entry['windows'] for entry in parents)
    fields(registry,{'schema':'ucf_dense_test_predictions_v1','purpose':'ucf_dense_fixed12_test_predictions',
        'status':'completed','passed':True,'execution_manifest':str(execution_manifest_path),
        'execution_manifest_sha256':pins[str(execution_manifest_path)],'model_count':12,'parents_per_model':290,
        'parent_predictions':3480,'test_windows':12*windows,'batch_size':4,
        'source_execution_manifest':manifest['source_execution_manifest'],'source_execution_sha256':manifest['source_execution_sha256'],
        'prepared_protocol':manifest['prepared_protocol'],'prepared_protocol_sha256':manifest['prepared_protocol_sha256'],
        'actual_reference_values_accessed':False,'training_performed':False,'anomaly_metrics_computed':False},
        'All12 complete prediction streams must be sealed before any actual reference values.')
    plan_path=verified(registry['inference_plan_path'],registry['inference_plan_sha256'],pins)
    if plan_path!=directory/'inference_plan.json': raise ValueError('Unexpected inference plan location.')
    plan=read(plan_path)
    fields(plan,{'schema':'ucf_dense_test_prediction_plan_v1','purpose':registry['purpose'],
        'execution_manifest':str(execution_manifest_path),'execution_manifest_sha256':pins[str(execution_manifest_path)],
        'model_ids':list(MODEL_IDS),'test_parents':official,'batch_size':4,
        'parent_predictions_planned':3480,'test_windows_planned':12*windows,
        'output_archive_keys':sorted(PAYLOAD_FIELDS),'validation_witness_required_before_any_test_forward':True,
        'actual_reference_values_accessed':False,'training_performed':False,'anomaly_metrics_computed':False},
        'Inference plan differs from complete prospective execution scope.')
    if manifest['evidence_sha256'].get(plan['script_path'])!=plan['script_sha256']:
        raise ValueError('Inference caller lacks its prospective code pin.')
    verified(plan['script_path'],plan['script_sha256'],pins)
    gate_path=verified(registry['validation_witness_gate_path'],registry['validation_witness_gate_sha256'],pins)
    if gate_path!=directory/'validation_witness_gate.json': raise ValueError('Unexpected validation gate location.')
    gate=read(gate_path)
    fields(gate,{'schema':'ucf_dense_validation_witness_gate_v1','purpose':'all12_exact_prior_GPU_QA_replay_before_test',
        'passed':True,'status':'completed','batch_size':4,'models_planned':list(MODEL_IDS),
        'prior_GPU_QA_report':manifest['validation_gpu_qa_report'],'prior_GPU_QA_report_sha256':manifest['validation_gpu_qa_sha256'],
        'test_forward_performed':False,'actual_reference_values_accessed':False,'training_performed':False,'anomaly_metrics_computed':False},
        'All12 prior validation GPU witnesses must pass before test.')
    if gate.get('validation_inputs')!=read(manifest['validation_gpu_qa_plan'])['validation_inputs']:
        raise ValueError('Ordered validation witness input selection changed.')
    verified(gate['input_tensors_path'],gate['input_tensors_sha256'],pins)
    if [item.get('id') for item in gate.get('model_results',[])]!=list(MODEL_IDS):
        raise ValueError('A complete twelve-model witness gate is mandatory.')
    prior_models={item['id']:item for item in read(manifest['validation_gpu_qa_report'])['model_results']}
    for task,item in zip(tasks,gate['model_results'],strict=True):
        fields(item,{'id':task['id'],'passed':True,'window_count':12,'exact_prior_GPU_QA_match':True,
            'checkpoint_sha256':task['checkpoint_sha256'],'model_state_before':task['model_state_sha256'],
            'model_state_after':task['model_state_sha256']},'Validation witness model identity/reproduction failed.')
        expected_prior=prior_models[task['id']]
        if item['prior_path']!=expected_prior['path'] or item['prior_sha256']!=expected_prior['sha256']:
            raise ValueError('Witness prior archive differs from the approved model-specific GPU QA.')
        actual=load_npz(item['path'],item['sha256'],pins);prior=load_npz(item['prior_path'],item['prior_sha256'],pins)
        if set(actual)!=set(RAW_FIELDS) or set(prior)!=set(RAW_FIELDS) or any(
                actual[key].dtype!=np.float32 or actual[key].shape!=(12,) or not np.array_equal(actual[key],prior[key]) for key in RAW_FIELDS):
            raise ValueError('Validation witness archives no longer reproduce exactly.')
    entries=registry.get('models')
    if not isinstance(entries,list) or [item.get('id') for item in entries]!=list(MODEL_IDS):
        raise ValueError('All twelve canonical model registry entries are mandatory.')
    predictions={};previous_end=timestamp(registry['test_forward_started_utc'])
    prepared_cache={}
    for parent in parents:
        for pk,sk in [('input_audit_path','input_audit_sha256'),('timeline_path','timeline_sha256'),('windows_path','windows_sha256')]:
            verified(parent[pk],parent[sk],pins)
        prepared_cache[parent['sample_id']]=load_npz(parent['windows_path'],parent['windows_sha256'],pins)
    artifact_paths=set()
    for task,item in zip(tasks,entries,strict=True):
        fields(item,{'id':task['id'],'passed':True,'parent_count':290,'windows':windows,'native_frames':1111808,
            'checkpoint_sha256':task['checkpoint_sha256'],'model_state_before':task['model_state_sha256'],
            'model_state_after':task['model_state_sha256']},'Sealed model coverage or checkpoint identity differs.')
        model_path=verified(item['path'],item['sha256'],pins)
        if model_path!=directory/'models'/task['id']/'model_registry.json': raise ValueError('Model registry path differs.')
        model=read(model_path)
        fields(model,{'schema':'ucf_dense_model_predictions_v1','purpose':'ucf_dense_fixed12_model_test_predictions',
            'id':task['id'],'passed':True,'status':'completed','parent_count':290,'windows':windows,'native_frames':1111808,
            'epoch':10,'global_step':1590,'fusion_mask':task['fusion_mask'],'checkpoint_sha256':task['checkpoint_sha256'],
            'model_state_before':task['model_state_sha256'],'model_state_after':task['model_state_sha256'],
            'execution_manifest_sha256':pins[str(execution_manifest_path)],'validation_witness_gate_path':str(gate_path),
            'validation_witness_gate_sha256':registry['validation_witness_gate_sha256'],
            'actual_reference_values_accessed':False,'training_performed':False,'anomaly_metrics_computed':False},
            'A complete unchanged terminal model stream must be sealed.')
        start,end=timestamp(model['started_utc']),timestamp(model['completed_utc'])
        if not previous_end<=start<=end<=timestamp(registry['completed_utc']): raise ValueError('Sequential model seal chronology differs.')
        previous_end=end
        rows=model.get('parents')
        if not isinstance(rows,list) or [row.get('sample_id') for row in rows]!=official:
            raise ValueError('A model changed complete ordered parent membership.')
        predictions[task['id']]={};previous_parent=start
        for parent,row in zip(parents,rows,strict=True):
            sid=parent['sample_id'];n=parent['native_frames'];w=parent['windows']
            fields(row,{'sample_id':sid,'split':'test','passed':True,'window_count':w,'native_frame_count':n},
                'Parent registry coverage differs.')
            parent_path=verified(row['path'],row['sha256'],pins)
            if parent_path!=model_path.parent/'parents'/(sid+'.json') or str(parent_path) in artifact_paths:
                raise ValueError('Parent archive aliases another stream or changed path.')
            artifact_paths.add(str(parent_path));record=read(parent_path)
            fields(record,{'schema':'ucf_dense_parent_predictions_v1','model_id':task['id'],'sample_id':sid,'split':'test',
                'video_path':parent['video_path'],'window_count':w,'native_frame_count':n,'passed':True,
                'prepared_windows_path':parent['windows_path'],'prepared_windows_sha256':parent['windows_sha256'],
                'timeline_path':parent['timeline_path'],'timeline_sha256':parent['timeline_sha256'],
                'input_audit_path':parent['input_audit_path'],'input_audit_sha256':parent['input_audit_sha256'],
                'archive_path':row['archive_path'],'archive_sha256':row['archive_sha256'],
                'model_state_after':task['model_state_sha256'],'checkpoint_sha256':task['checkpoint_sha256'],
                'fusion_mask':task['fusion_mask'],'batch_size':4,'final_batch_size':((w-1)%4)+1,
                'complete_EOF_consumed':True,'actual_reference_values_accessed':False,'training_performed':False},
                'Parent inference seal or native input provenance differs.')
            raw=source['raw_input_identity'][parent['video_path']]
            validate_raw_seal(record['raw_before'],record['raw_after'],raw,Path(parent['video_path']).stat())
            completed=timestamp(record['completed_utc'])
            if not previous_parent<=completed<=end: raise ValueError('Parent seal chronology differs.')
            previous_parent=completed
            archive=Path(row['archive_path'])
            if archive!=parent_path.with_suffix('.npz') or str(archive) in artifact_paths:
                raise ValueError('Prediction NPZ path aliases another stream or parent.')
            artifact_paths.add(str(archive))
            arrays=load_npz(archive,row['archive_sha256'],pins)
            specs={key:{'dtype':str(value.dtype),'shape':list(value.shape)} for key,value in arrays.items()}
            if record.get('archive_arrays')!=specs: raise ValueError('Prediction archive shape registry differs.')
            predictions[task['id']][sid]=verify_native_archive(arrays,prepared_cache[sid],n,w)
    audit_path=Path(prediction_audit_path).resolve();audit_sha=file_hash(audit_path);verified(audit_path,audit_sha,pins)
    audit=read(audit_path)
    # Prospective execution evidence is validated by the common reader. The
    # independent replay must additionally bind its complete consumed prediction
    # closure, excluding this newly produced audit file itself.
    required={path:sha for path,sha in pins.items() if path not in manifest['evidence_sha256'] and path!=str(audit_path)}
    required.update({manifest['source_execution_manifest']:manifest['source_execution_sha256'],
        manifest['prepared_protocol']:manifest['prepared_protocol_sha256']})
    for parent in parents:
        for pk,sk in [('input_audit_path','input_audit_sha256'),('timeline_path','timeline_sha256'),('windows_path','windows_sha256')]:
            required[parent[pk]]=parent[sk]
    closure=validate_independent_receipt(audit,execution_manifest_path,pins[str(execution_manifest_path)],registry_path,
        registry_sha,tasks,required,windows)
    for path,sha in closure.items(): verified(path,sha,pins)
    validate_chronology(registry['started_utc'],plan['created_utc'],gate['completed_utc'],
        registry['test_forward_started_utc'],registry['completed_utc'],audit['started_utc'],audit['completed_utc'],now())
    auditor=str(ROOT/'scripts/audit_ucf_dense_predictions_20261023.py')
    if auditor not in manifest['evidence_sha256']: raise ValueError('Independent prediction auditor lacks prospective code pin.')
    chronology={'inference_started_utc':registry['started_utc'],'inference_plan_created_utc':plan['created_utc'],
        'validation_witness_completed_utc':gate['completed_utc'],'test_forward_started_utc':registry['test_forward_started_utc'],
        'all_predictions_sealed_utc':registry['completed_utc'],'independent_audit_started_utc':audit['started_utc'],
        'independent_audit_completed_utc':audit['completed_utc']}
    return manifest,source,protocol,predictions,pins,chronology,source_rows


def run_scoring(args):
    output=Path(args.output_directory).resolve()
    if output.exists() or output.is_symlink(): raise ValueError('Scoring output must be new; no evidence is overwritten.')
    started=time.monotonic()
    manifest,source,protocol,predictions,pins,chronology,inputs=validate_seal(
        args.execution_manifest,args.prediction_registry,args.prediction_audit)
    output.mkdir(parents=True,exist_ok=False)
    labels_opened=False;metrics_started=False
    try:
        reference=manifest['reference']
        lock={'schema':'ucf_dense_scoring_lock_v1','created_utc':now(),
            'execution_manifest_sha256':file_hash(args.execution_manifest),
            'prediction_registry_sha256':file_hash(args.prediction_registry),'prediction_audit_sha256':file_hash(args.prediction_audit),
            'all_twelve_complete_streams_and_independent_replay_authenticated':True,
            'reference_values_read_in_this_scoring_run':False,'anomaly_metrics_computed':False,
            'chronology':chronology,'artifact_sha256':pins,'reference':reference,'statistics':manifest['statistics'],
            'historically_pristine_test_claim':False,'prior_structural_interval_access_disclosed':True}
        put(output/'evaluation_lock.json',lock)
        adjustments=read(reference['expected_support_adjustments_path'])
        labels_opened=True
        labels,structural_audit=load_frame_references(reference['path'],inputs,expected_sha256=reference['sha256'],
            policy=reference['policy'],expected_support_adjustments=adjustments,
            predictions_sealed=True,independent_replay_passed=True)
        records=[{'sample_id':row['sample_id'],'frame_count':row['decoded_frames']} for row in inputs]
        views=protocol['test_content_views'];canonical=views['canonical_test_sample_ids'];groups=views['content_groups']
        y,g,mask,clusters,strata=canonical_data(records,canonical,groups,labels)
        if (len(clusters)!=289 or int((strata==0).sum())!=149 or int((strata==1).sum())!=140
                or sum(not bool(labels[row['sample_id']].any()) for row in records)!=150
                or len(y)!=1111808 or len(adjustments)!=5):
            raise ValueError('Actual references differ from frozen289-component149/140 strata or complete native support.')
        with (output/'reference_labels.npz').open('xb') as stream: np.savez_compressed(stream,**labels)
        put(output/'reference_integrity.json',{'passed':True,'created_utc':now(),'parents':290,'native_frames':len(y),
            'normal_components':149,'anomalous_components':140,'structural_audit':structural_audit,
            'actual_full_native_label_arrays_constructed':True,'reference_values_parsed_once_after_full_seal_and_audit':True,
            'reference_path':reference['path'],'reference_sha256':reference['sha256'],
            'reference_labels_sha256':file_hash(output/'reference_labels.npz'),
            'expected_support_adjustments_sha256':reference['expected_support_adjustments_sha256']})
        metrics_started=True
        statistics,arrays=evaluate_models(records,predictions,labels,canonical,groups,
            bootstrap_replicates=BOOTSTRAP_REPLICATES,bootstrap_seed=BOOTSTRAP_SEED,bootstrap_chunk_size=4)
        with (output/'bootstrap_arrays.npz').open('xb') as stream: np.savez_compressed(stream,**arrays)
        for path,sha in pins.items(): verified(path,sha,{})
        for pk,sk in [('path','sha256'),('expected_support_adjustments_path','expected_support_adjustments_sha256')]:
            verified(reference[pk],reference[sk],{})
        result={'schema':'ucf_dense_fixed12_results_v1','purpose':'fixed12_UCF_dense_native_frame_followup_results',
            'status':'completed','completed_utc':now(),'statistics':statistics,
            'execution_statistics_contract':manifest['statistics'],
            'execution_manifest_sha256':file_hash(args.execution_manifest),
            'prediction_registry_sha256':file_hash(args.prediction_registry),'prediction_audit_sha256':file_hash(args.prediction_audit),
            'evaluation_lock_sha256':file_hash(output/'evaluation_lock.json'),
            'reference_integrity_sha256':file_hash(output/'reference_integrity.json'),
            'reference_labels_sha256':file_hash(output/'reference_labels.npz'),
            'bootstrap_arrays_sha256':file_hash(output/'bootstrap_arrays.npz'),
            'all_twelve_streams_and_independent_replay_before_label_arrays':True,
            'both_views_reported':True,'new_training_performed':False,'test_thresholds_fitted':False,
            'historically_pristine_test_claim':False,'prior_test_outcome_exposure_disclosed':True,
            'published_baseline_superiority_claim':False,'population_caption_benefit_claim':False,
            'elapsed_seconds':time.monotonic()-started}
        put(output/'results.json',result)
        put(output/'status.json',{'status':'completed','actual_reference_values_accessed':True,
            'anomaly_metrics_computed':True,'results_sha256':file_hash(output/'results.json')})
        print(json.dumps({'status':'completed','results':str(output/'results.json'),'results_sha256':file_hash(output/'results.json')}),flush=True)
        return result
    except BaseException as error:
        put(output/'status.json',{'status':'failed','actual_reference_values_accessed':labels_opened,
            'anomaly_metrics_started':metrics_started,'error_type':type(error).__name__,'error':str(error)})
        raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execution-manifest',required=True,type=Path)
    p.add_argument('--prediction-registry',required=True,type=Path)
    p.add_argument('--prediction-audit',required=True,type=Path)
    p.add_argument('--output-directory',required=True,type=Path)
    return run_scoring(p.parse_args(argv))


if __name__=='__main__':main()
