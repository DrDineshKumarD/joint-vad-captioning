"""Synthetic native frame statistics and scorer gating tests; no real outcomes."""
from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from vad import ucf_dense_metrics_20261023 as metrics


def fixture():
    records=[{'sample_id':sid,'frame_count':4} for sid in ('n','n_alias','a','b')]
    labels={'n':np.array([0,0,0,0],np.uint8),'n_alias':np.array([0,0,0,0],np.uint8),
        'a':np.array([0,0,1,1],np.uint8),'b':np.array([0,1,0,0],np.uint8)}
    groups={'n':'normal','n_alias':'normal','a':'event_a','b':'event_b'}
    base={'n':np.array([.1,.4,.4,.9],np.float64),'n_alias':np.array([.1,.4,.4,.9],np.float64),
        'a':np.array([.1,.6,.6,.9],np.float64),'b':np.array([.9,.4,.1,.1],np.float64)}
    scores={}
    for i,model in enumerate(metrics.MODEL_IDS):
        reverse=model.endswith('D') or model.endswith('C')
        scores[model]={sid:(1-values if reverse else values).astype(np.float64) for sid,values in base.items()}
    return records,scores,labels,['n','a','b'],groups


class DenseMetricsTests(unittest.TestCase):
    def test_tied_integer_component_metrics_match_direct_sklearn(self):
        rng=np.random.default_rng(731)
        y=np.array([0,1,0,1,1,0,0,1,0,1],np.uint8)
        s=np.array([.1,.1,.3,.3,.3,.5,.5,.7,.7,.9],np.float64)
        g=np.array([0,0,1,1,2,2,0,1,2,0],np.int32)
        prepared=metrics.build_ranked_cluster_counts(y,s,g,3)
        weights=rng.integers(1,4,size=(13,3),dtype=np.int64)
        actual=metrics.exact_weighted_metrics(prepared,weights,3)
        for i,w in enumerate(weights):
            expected=[roc_auc_score(y,s,sample_weight=w[g]),average_precision_score(y,s,sample_weight=w[g])]
            np.testing.assert_allclose(actual[:,i],expected,rtol=0,atol=1e-14)
        np.testing.assert_array_equal(actual,metrics.exact_weighted_metrics(prepared,weights,1))

    def test_component_counts_compress_exact_ties_without_binning(self):
        y=np.tile(np.array([0,1],np.uint8),1000)
        s=np.repeat(np.array([.5,np.nextafter(.5,1.)]),1000)
        g=np.tile(np.array([0,1],np.int32),1000)
        prepared=metrics.build_ranked_cluster_counts(y,s,g,2)
        self.assertEqual(prepared.distinct_score_count,2)
        self.assertLessEqual(prepared.positive.nnz+prepared.negative.nnz,8)
        self.assertEqual(prepared.frame_count,2000)

    def test_both_views_all12_models_and_matched_seed_contrasts(self):
        records,scores,labels,unique,groups=fixture()
        result,arrays=metrics.evaluate_models(records,scores,labels,unique,groups,bootstrap_replicates=101)
        self.assertEqual(arrays['metric_draws_by_view_model_endpoint'].shape,(2,12,2,101))
        self.assertEqual(arrays['matched_seed_mean_effect_draws_by_view_contrast_endpoint'].shape,(2,4,2,101))
        self.assertEqual(result['views']['official_290']['native_frames'],16)
        self.assertEqual(result['views']['canonical_289']['native_frames'],12)
        self.assertEqual(result['bootstrap']['normal_components'],1)
        self.assertEqual(result['bootstrap']['anomalous_components'],2)
        weights=arrays['component_multiplicities']
        np.testing.assert_array_equal(weights[:,0],np.ones(101,dtype=np.uint16))
        np.testing.assert_array_equal(weights[:,1:].sum(axis=1),np.full(101,2))
        for vi,ids in enumerate((['n','n_alias','a','b'],unique)):
            y=np.concatenate([labels[sid] for sid in ids])
            gi=np.concatenate([np.full(4,['normal','event_a','event_b'].index(groups[sid])) for sid in ids])
            for mi,model in enumerate(metrics.MODEL_IDS):
                s=np.concatenate([scores[model][sid] for sid in ids])
                for draw in (None,57,100):
                    w=None if draw is None else weights[draw,gi]
                    expected=[roc_auc_score(y,s,sample_weight=w),average_precision_score(y,s,sample_weight=w)]
                    actual=(arrays['point_metrics_by_view_model_endpoint'][vi,mi] if draw is None
                        else arrays['metric_draws_by_view_model_endpoint'][vi,mi,:,draw])
                    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-14)
        draws=arrays['metric_draws_by_view_model_endpoint']
        d=[metrics.MODEL_IDS.index(f's{s}-D') for s in metrics.SEEDS]
        b=[metrics.MODEL_IDS.index(f's{s}-B') for s in metrics.SEEDS]
        expected=(draws[:,d]-draws[:,b]).mean(axis=1)
        np.testing.assert_array_equal(arrays['matched_seed_mean_effect_draws_by_view_contrast_endpoint'][:,0],expected)
        primary=result['views']['official_290']['paired_seed_contrasts']['D_minus_B']['frame_roc_auc']
        self.assertFalse(primary['exploratory'])
        self.assertTrue(result['views']['canonical_289']['paired_seed_contrasts']['D_minus_B']['frame_roc_auc']['exploratory'])

    def test_shared_seed_determinism_and_chunk_independence(self):
        args=fixture()
        records,scores,labels,unique,groups=args
        a,aa=metrics.evaluate_models(records,scores,labels,unique,groups,bootstrap_replicates=7,bootstrap_chunk_size=1)
        b,bb=metrics.evaluate_models(records,scores,labels,unique,groups,bootstrap_replicates=7,bootstrap_chunk_size=4)
        for key in aa:
            np.testing.assert_array_equal(aa[key],bb[key])

    def test_duplicate_component_temporal_conflict_fails_before_metrics(self):
        records,scores,labels,unique,groups=fixture()
        labels['n_alias'][0]=1
        with mock.patch.object(metrics,'exact_weighted_metrics',side_effect=AssertionError('must not score')),self.assertRaisesRegex(ValueError,'aliases'):
            metrics.evaluate_models(records,scores,labels,unique,groups,bootstrap_replicates=3)

    def test_all_models_coverage_checked_before_any_metric(self):
        for mutation in ('model','parent','short','dtype','nan','range'):
            records,scores,labels,unique,groups=fixture()
            if mutation=='model': scores.pop(metrics.MODEL_IDS[-1])
            elif mutation=='parent': scores[metrics.MODEL_IDS[-1]].pop('b')
            elif mutation=='short': scores[metrics.MODEL_IDS[-1]]['b']=np.ones(3,np.float64)
            elif mutation=='dtype': scores[metrics.MODEL_IDS[-1]]['b']=np.ones(4,np.float32)
            elif mutation=='nan': scores[metrics.MODEL_IDS[-1]]['b'][0]=np.nan
            else: scores[metrics.MODEL_IDS[-1]]['b'][0]=1.1
            with self.subTest(mutation=mutation),mock.patch.object(metrics,'exact_weighted_metrics',side_effect=AssertionError('must not score')),self.assertRaises(ValueError):
                metrics.evaluate_models(records,scores,labels,unique,groups,bootstrap_replicates=3)

    def test_rejects_incomplete_float_labels_and_bad_unique_membership(self):
        for mutation in ('short','float','nonbinary','unique'):
            records,scores,labels,unique,groups=fixture()
            if mutation=='short': labels['a']=labels['a'][:-1]
            elif mutation=='float': labels['a']=labels['a'].astype(float)
            elif mutation=='nonbinary': labels['a'][0]=2
            else: unique=['n','n_alias','a']
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                metrics.evaluate_models(records,scores,labels,unique,groups,bootstrap_replicates=3)

    def test_pooled_metrics_weight_every_frame_in_unequal_length_parents(self):
        records,scores,labels,unique,groups=fixture()
        records[-1]['frame_count']=12
        labels['b']=np.tile(labels['b'],3)
        for model in metrics.MODEL_IDS: scores[model]['b']=np.tile(scores[model]['b'],3)
        result,arrays=metrics.evaluate_models(records,scores,labels,unique,groups,bootstrap_replicates=3)
        y=np.concatenate([labels[row['sample_id']] for row in records])
        s=np.concatenate([scores['s42-B'][row['sample_id']] for row in records])
        expected=[roc_auc_score(y,s),average_precision_score(y,s)]
        np.testing.assert_allclose(arrays['point_metrics_by_view_model_endpoint'][0,1],expected,rtol=0,atol=1e-14)
        self.assertEqual(result['views']['official_290']['native_frames'],24)


    def test_normal_and_anomalous_component_strata_are_both_required(self):
        records,scores,labels,unique,groups=fixture()
        labels={sid:np.ones(4,np.uint8) for sid in labels}
        with self.assertRaises(ValueError):
            metrics.evaluate_models(records,scores,labels,unique,groups,bootstrap_replicates=3)

    def test_one_probability_tie_has_chance_roc_and_prevalence_ap(self):
        records,scores,labels,unique,groups=fixture()
        scores={model:{sid:np.full(4,.37,np.float64) for sid in labels} for model in metrics.MODEL_IDS}
        result,arrays=metrics.evaluate_models(records,scores,labels,unique,groups,bootstrap_replicates=3)
        for vi,view in enumerate(metrics.VIEWS):
            np.testing.assert_array_equal(arrays['point_metrics_by_view_model_endpoint'][vi,:,0],np.full(12,.5))
            prevalence=result['views'][view]['anomaly_prevalence']
            np.testing.assert_array_equal(arrays['point_metrics_by_view_model_endpoint'][vi,:,1],np.full(12,prevalence))


ROOT=Path(__file__).resolve().parents[1]
SCORER_SPEC=importlib.util.spec_from_file_location('dense_scorer',ROOT/'scripts/score_ucf_dense_20261023.py')
scorer=importlib.util.module_from_spec(SCORER_SPEC)
SCORER_SPEC.loader.exec_module(scorer)


class DenseScorerGateTests(unittest.TestCase):
    def payload(self):
        prepared={'native_ordinal0':np.arange(6,dtype=np.int64),
            'native_support_votes':np.array([1,1,2,2,1,1],np.int32),
            'native_support_start0':np.array([0,2],np.int64),'native_support_stop0':np.array([4,6],np.int64)}
        arrays={key:np.array([.25,.75],np.float32) for key in scorer.RAW_FIELDS}
        arrays['native_frame_scores']=np.array([.25,.25,.5,.5,.75,.75],np.float64)
        arrays['native_votes']=prepared['native_support_votes'].copy()
        return arrays,prepared

    def test_complete_native_archive_and_bitexact_probability_means(self):
        arrays,prepared=self.payload()
        actual=scorer.verify_native_archive(arrays,prepared,6,2)
        np.testing.assert_array_equal(actual,[.25,.25,.5,.5,.75,.75])
        arrays['native_frame_scores'][2]=np.nextafter(.5,1.)
        with self.assertRaisesRegex(ValueError,'bit-exact'):
            scorer.verify_native_archive(arrays,prepared,6,2)

    def test_rejects_missing_native_position_bad_votes_dtype_and_boundary(self):
        for mutation in ('count','votes','dtype','ordinal','boundary','nan','schema'):
            arrays,prepared=self.payload()
            if mutation=='count': arrays['native_frame_scores']=arrays['native_frame_scores'][:-1]
            elif mutation=='votes': arrays['native_votes'][0]=0
            elif mutation=='dtype': arrays['native_frame_scores']=arrays['native_frame_scores'].astype(np.float32)
            elif mutation=='ordinal': prepared['native_ordinal0'][0]=1
            elif mutation=='boundary': prepared['native_support_stop0'][-1]=7
            elif mutation=='nan': arrays['probabilities'][0]=np.nan
            else: arrays['binary_label']=np.array([1])
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                scorer.verify_native_archive(arrays,prepared,6,2)

    def receipt(self):
        tasks=[{'id':model,'checkpoint_sha256':f'{i:064x}','model_state_sha256':f'{100+i:064x}'} for i,model in enumerate(metrics.MODEL_IDS)]
        pins={'/fixture/registry.json':'a'*64,'/fixture/parent.npz':'b'*64}
        audit={'schema':'ucf_dense_prediction_audit_v1','purpose':'independent_ucf_dense_complete_prediction_replay',
            'status':'completed','passed':True,'execution_manifest':'/fixture/manifest.json','execution_manifest_sha256':'c'*64,
            'prediction_registry':'/fixture/registry.json','prediction_registry_sha256':'a'*64,
            'model_count':12,'parents_per_model':290,'native_frames_per_model':1111808,'windows_per_model':36898,
            'complete_archive_replay':True,'actual_reference_values_accessed':False,'model_inference_performed':False,'GPU_used':False,
            'artifact_sha256':pins.copy(),'chronology':{'all_test_predictions_sealed_before_audit':True,
                'validation_witness_complete_before_first_test_forward':True},
            'models':[{'id':t['id'],'parents':290,'native_frames':1111808,'windows':36898,'bitexact_native_replay':True,
                'checkpoint_sha256':t['checkpoint_sha256'],'model_state_before':t['model_state_sha256'],
                'model_state_after':t['model_state_sha256']} for t in tasks]}
        args=(Path('/fixture/manifest.json'),'c'*64,Path('/fixture/registry.json'),'a'*64,tasks,pins,36898)
        return audit,args

    def test_audit_must_bind_every_archive_model_count_and_identity(self):
        audit,args=self.receipt()
        self.assertEqual(scorer.validate_independent_receipt(audit,*args),audit['artifact_sha256'])
        for mutation in ('pin','model','identity','flag','boolean','reference','coverage'):
            bad=copy.deepcopy(audit)
            if mutation=='pin': bad['artifact_sha256'].pop('/fixture/parent.npz')
            elif mutation=='model': bad['models'].reverse()
            elif mutation=='identity': bad['models'][-1]['checkpoint_sha256']='f'*64
            elif mutation=='flag': bad['complete_archive_replay']=False
            elif mutation=='boolean': bad['passed']=1
            elif mutation=='reference': bad['actual_reference_values_accessed']=True
            else: bad['models'][-1]['native_frames']-=1
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                scorer.validate_independent_receipt(bad,*args)

    def test_complete_seal_and_audit_chronology_precede_labels(self):
        dates=[f'2026-10-23T00:00:0{i}+00:00' for i in range(8)]
        scorer.validate_chronology(*dates)
        for change in ('naive','audit_before_seal','witness_after_test'):
            bad=dates.copy()
            if change=='naive': bad[0]='2026-10-23T00:00:00'
            elif change=='audit_before_seal': bad[5]=dates[3]
            else: bad[2]=dates[4]
            with self.subTest(change=change),self.assertRaises(ValueError):
                scorer.validate_chronology(*bad)

    def test_failed_prediction_gate_cannot_open_reference_loader_or_create_output(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'not-created'
            args=SimpleNamespace(output_directory=output,execution_manifest='/fixture/manifest.json',
                prediction_registry='/fixture/registry.json',prediction_audit='/fixture/audit.json')
            with mock.patch.object(scorer,'validate_seal',side_effect=ValueError('incomplete predictions')), \
                    mock.patch.object(scorer,'load_frame_references',side_effect=AssertionError('references must remain unopened')):
                with self.assertRaises(ValueError): scorer.run_scoring(args)
            self.assertFalse(output.exists())

    def test_raw_seal_includes_device_inode_and_same_before_after(self):
        from types import SimpleNamespace
        baseline={'sha256':'a'*64,'bytes':7,'mtime_ns':9}
        current=SimpleNamespace(st_dev=4,st_ino=5)
        observed={**baseline,'device':4,'inode':5}
        scorer.validate_raw_seal(observed,observed,baseline,current)
        bad=dict(observed,inode=6)
        with self.assertRaises(ValueError):scorer.validate_raw_seal(observed,bad,baseline,current)

    def test_duplicate_json_keys_and_nonfinite_literals_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'receipt.json'
            for text in ('{"passed":true,"passed":false}','{"value":NaN}'):
                path.write_text(text)
                with self.assertRaises(ValueError):scorer.read(path)


if __name__=='__main__': unittest.main()
