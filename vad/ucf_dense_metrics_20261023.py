"""Pure fixed12 native UCF frame ROC/AP with shared component uncertainty.

No file access. Actual references and scores must already pass the separate
sealed-prediction/replay gate. Exact tied-score×component counts are sufficient
statistics, never score bins. Whole components are resampled within the two
parent-video strata, keeping every native frame and both duplicate aliases in
the official view. All twelve fitted models and both views share one draw stream.
"""
from __future__ import annotations
from collections.abc import Mapping,Sequence
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from vad.ucf_source_metrics_20261023 import canonical_membership,draw_component_multiplicities
from vad.xd_metrics import build_ranked_cluster_counts
from vad.ubnormal_metrics_20261022 import exact_weighted_metrics

SEEDS=(42,43,44)
VARIANTS=tuple('ABCD')
MODEL_IDS=tuple(f's{seed}-{arm}' for seed in SEEDS for arm in VARIANTS)
VIEWS=('official_290','canonical_289')
ENDPOINTS=('frame_roc_auc','frame_average_precision')
CONTRASTS={'D_minus_B':('D','B'),'C_minus_A':('C','A'),'B_minus_A':('B','A'),'D_minus_C':('D','C')}
BOOTSTRAP_REPLICATES=10000
BOOTSTRAP_SEED=20261023


def canonical_data(records,unique_ids,content_groups,labels_by_parent):
    if isinstance(records,(str,bytes)) or not isinstance(records,Sequence) or not records:
        raise ValueError('Require all canonical native parent records.')
    identifiers=[]
    for row in records:
        if (not isinstance(row,Mapping) or not isinstance(row.get('sample_id'),str)
                or not row['sample_id'] or type(row.get('frame_count')) is not int or row['frame_count']<1):
            raise ValueError('Every native parent requires a unique ID and positive integer frame count.')
        identifiers.append(row['sample_id'])
    official,unique,clusters=canonical_membership(identifiers,unique_ids,content_groups)
    if not isinstance(labels_by_parent,Mapping) or set(labels_by_parent)!=set(official):
        raise ValueError('All full native labels are mandatory before view selection.')
    group_index={group:i for i,group in enumerate(clusters)}
    labels,groups,canonical_mask=[],[],[]
    group_targets={};group_classes={}
    for row in records:
        sid=row['sample_id'];count=row['frame_count'];group=content_groups[sid]
        target=np.asarray(labels_by_parent[sid])
        if target.dtype.kind not in 'biu' or target.shape!=(count,) or not np.isin(target,(0,1)).all():
            raise ValueError('Every reference must retain full native coverage with literal binary values.')
        if group in group_targets and not np.array_equal(group_targets[group],target):
            raise ValueError('Exact-content aliases must have identical full temporal targets.')
        group_targets[group]=target
        group_classes[group]=int(target.any())
        labels.append(target.astype(np.uint8,copy=False))
        groups.append(np.full(count,group_index[group],dtype=np.int32))
        canonical_mask.append(np.full(count,sid in unique,dtype=np.bool_))
    y,g,mask=np.concatenate(labels),np.concatenate(groups),np.concatenate(canonical_mask)
    if len(clusters)<2 or set(group_classes.values())!={0,1}:
        raise ValueError('Both normal-video and anomalous-video component strata are required.')
    for selected in (np.ones(len(y),dtype=np.bool_),mask):
        if np.unique(y[selected]).size!=2:
            raise ValueError('Both frame classes must occur in both fixed views.')
    return y,g,mask,clusters,np.asarray([group_classes[group] for group in clusters],dtype=np.uint8)


def validate_predictions(records,predictions):
    identifiers={row['sample_id'] for row in records}
    if not isinstance(predictions,Mapping) or set(predictions)!=set(MODEL_IDS):
        raise ValueError('All twelve fixed A/B/C/D models are mandatory.')
    result={}
    for model in MODEL_IDS:
        rows=predictions[model]
        if not isinstance(rows,Mapping) or set(rows)!=identifiers:
            raise ValueError('Every model must cover all official parents before any metric.')
        result[model]={}
        for row in records:
            values=np.asarray(rows[row['sample_id']])
            if (values.dtype!=np.dtype('float64') or values.shape!=(row['frame_count'],)
                    or not np.isfinite(values).all() or np.any((values<0)|(values>1))):
                raise ValueError('Require unmodified finite float64 native probability vectors with complete support.')
            result[model][row['sample_id']]=values
    return result


def _summary(values,draws):
    values=np.asarray(values,dtype=np.float64)
    interval=np.quantile(draws,(.025,.975),method='linear')
    return {'equal_weight_mean':float(values.mean()),'sample_SD_across_source_seeds':float(values.std(ddof=1)),
        'values_in_seed_order':values.tolist(),'conditional_95_percentile_interval':interval.tolist(),
        'interval_includes_zero':bool(interval[0]<=0<=interval[1])}


def evaluate_models(records,predictions_by_model,labels_by_parent,unique_ids,content_groups,
                    *,bootstrap_replicates=BOOTSTRAP_REPLICATES,bootstrap_seed=BOOTSTRAP_SEED,
                    bootstrap_chunk_size=4):
    """Compute all endpoints from exact native arrays after complete input gates.

    Smaller explicit draw counts are only for synthetic tests. The production
    scorer fixes10,000 and20261023; strata have149 normal and140 anomalous
    components. No framewise/seed resampling, score normalization or thresholds.
    """
    y,g,mask,clusters,strata=canonical_data(records,unique_ids,content_groups,labels_by_parent)
    scores=validate_predictions(records,predictions_by_model)
    if type(bootstrap_chunk_size) is not int or bootstrap_chunk_size<1:
        raise ValueError('Bootstrap chunk size must be a positive integer.')
    weights=draw_component_multiplicities(strata,replicates=bootstrap_replicates,seed=bootstrap_seed)
    draws=np.empty((len(VIEWS),len(MODEL_IDS),len(ENDPOINTS),bootstrap_replicates),dtype=np.float64)
    points=np.empty((len(VIEWS),len(MODEL_IDS),len(ENDPOINTS)),dtype=np.float64)
    frame_totals=np.empty((2,2,len(clusters)),dtype=np.int64)
    result={'schema':'ucf_dense_metrics_v1','model_ids':list(MODEL_IDS),'training_seeds':list(SEEDS),
        'primary_view':VIEWS[0],'primary_endpoint':ENDPOINTS[0],'primary_contrast':'D_minus_B',
        'views_always_reported_together':True,'ensemble_predictions_used':False,
        'score_normalization_performed':False,'score_smoothing_performed':False,
        'threshold_fitting_performed':False,'views':{},'sklearn_crosschecks':[],
        'bootstrap':{'replicates':bootstrap_replicates,'seed':bootstrap_seed,
            'generator':'numpy.random.Generator(PCG64)','sampling':'Within parent-video normal/anomalous strata, multinomial same-stratum-size component draws; class0 thenclass1.',
            'component_ids_in_first_official_occurrence_order':clusters,
            'normal_components':int((strata==0).sum()),'anomalous_components':int((strata==1).sum()),
            'shared_across_all_twelve_models_both_endpoints_and_both_views':True,
            'all_native_frames_and_duplicate_aliases_retained_with_whole_component_multiplicity':True,
            'frames_resampled_individually':False,'training_seeds_resampled':False,
            'conditional_on_fixed_fitted_seeds_and_observed_class_strata':True,
            'invalid_draw_policy':'Fail as protocol error; no retry','rejected_draws':0,
            'confidence_level':.95,'percentile_method':'linear','multiplicity_adjustment':False},
        'implementation':{'integer_sparse_exact_score_tie_by_component_counts':True,'score_binning':False,
            'replicates_by_native_frames_weight_expansion':False,'bootstrap_chunk_size':bootstrap_chunk_size},
        'limitations':['UCF test and temporal structural values were previously observed; this is a disclosed follow-up.',
            'Conditional intervals fix the three fitted source seeds and observed video-class strata; not training-seed population uncertainty.',
            'Known exact-content components do not establish unknown recording or pretraining independence.',
            'The289 view is correlated sensitivity, not independent replication.',
            'Custom training/caption supervision and decoded native support differ from published benchmark implementations.',
            'Both B and D received auxiliary caption training; D minus B tests additional predicted-caption detector input.',
            'Exploratory contrasts have no multiplicity adjustment; no general caption-benefit conclusion is implied.']}
    representative=sorted({0,min(17,bootstrap_replicates-1),min(99,bootstrap_replicates-1)})
    identifiers=[row['sample_id'] for row in records]
    for vi,(view,selection) in enumerate(zip(VIEWS,(np.ones(len(y),dtype=np.bool_),mask),strict=True)):
        vy,vg=y[selection],g[selection]
        for label in (0,1):
            frame_totals[vi,label]=np.bincount(vg,weights=(vy==label),minlength=len(clusters)).astype(np.int64)
        if np.any(weights@frame_totals[vi,0]<=0) or np.any(weights@frame_totals[vi,1]<=0):
            raise ValueError('A stratified component draw lost a required frame class; no retry allowed.')
        per_model={};compression={}
        for mi,model in enumerate(MODEL_IDS):
            vector=np.concatenate([scores[model][sid] for sid in identifiers])[selection]
            prepared=build_ranked_cluster_counts(vy,vector,vg,len(clusters))
            unit=np.ones((1,len(clusters)),dtype=np.int64)
            point=exact_weighted_metrics(prepared,unit,bootstrap_chunk_size)[:,0]
            model_draws=exact_weighted_metrics(prepared,weights,bootstrap_chunk_size)
            points[vi,mi]=point;draws[vi,mi]=model_draws
            per_model[model]=dict(zip(ENDPOINTS,map(float,point),strict=True))
            compression[model]={'native_frames':len(vy),'distinct_exact_scores':prepared.distinct_score_count,
                'positive_nonzero_tie_component_cells':prepared.positive.nnz,
                'negative_nonzero_tie_component_cells':prepared.negative.nnz}
            for index in [None,*representative]:
                w=None if index is None else weights[index,vg]
                expected=np.asarray([roc_auc_score(vy,vector,sample_weight=w),average_precision_score(vy,vector,sample_weight=w)])
                actual=point if index is None else model_draws[:,index]
                difference=float(np.max(np.abs(expected-actual)))
                if not np.allclose(actual,expected,rtol=0,atol=1e-12):
                    raise ValueError('Independent full-frame weighted/unweighted sklearn ROC/AP crosscheck failed.')
                result['sklearn_crosschecks'].append({'view':view,'model_id':model,'draw':'point' if index is None else index,
                    'metrics':list(ENDPOINTS),'maximum_absolute_difference':difference})
            del prepared,vector,model_draws
        variant_summary={}
        for arm in VARIANTS:
            positions=[MODEL_IDS.index(f's{seed}-{arm}') for seed in SEEDS]
            variant_summary[arm]={endpoint:_summary(points[vi,positions,ei],draws[vi,positions,ei].mean(axis=0))
                for ei,endpoint in enumerate(ENDPOINTS)}
        contrasts={}
        for contrast,(left,right) in CONTRASTS.items():
            a=[MODEL_IDS.index(f's{seed}-{left}') for seed in SEEDS]
            b=[MODEL_IDS.index(f's{seed}-{right}') for seed in SEEDS]
            contrasts[contrast]={}
            for ei,endpoint in enumerate(ENDPOINTS):
                effects=(draws[vi,a,ei]-draws[vi,b,ei]).mean(axis=0)
                item=_summary(points[vi,a,ei]-points[vi,b,ei],effects)
                item['exploratory']=not (vi==0 and contrast=='D_minus_B' and ei==0)
                contrasts[contrast][endpoint]=item
        result['views'][view]={'parents':len(identifiers) if vi==0 else len(unique_ids),'native_frames':len(vy),
            'normal_frames':int((vy==0).sum()),'anomalous_frames':int(vy.sum()),
            'anomaly_prevalence':float(vy.mean()),'content_components':len(clusters),'sensitivity':vi==1,
            'per_model':per_model,'variant_summary':variant_summary,'paired_seed_contrasts':contrasts,
            'exact_count_compression':compression}
    effect_draws=np.empty((2,len(CONTRASTS),2,bootstrap_replicates),dtype=np.float64)
    for ci,(left,right) in enumerate(CONTRASTS.values()):
        a=[MODEL_IDS.index(f's{seed}-{left}') for seed in SEEDS];b=[MODEL_IDS.index(f's{seed}-{right}') for seed in SEEDS]
        effect_draws[:,ci]=(draws[:,a]-draws[:,b]).mean(axis=1)
    if int(weights.max())>np.iinfo(np.uint16).max:
        raise ValueError('Component multiplicities exceed artifact uint16 storage contract.')
    arrays={'model_ids':np.asarray(MODEL_IDS),'view_ids':np.asarray(VIEWS),'endpoint_ids':np.asarray(ENDPOINTS),
        'contrast_ids':np.asarray(list(CONTRASTS)),'component_ids':np.asarray(clusters),
        'component_video_class':strata,'component_multiplicities':weights.astype(np.uint16),
        'component_frame_class_counts_by_view':frame_totals,
        'point_metrics_by_view_model_endpoint':points,'metric_draws_by_view_model_endpoint':draws,
        'matched_seed_mean_effect_draws_by_view_contrast_endpoint':effect_draws,
        'official_parent_ids':np.asarray(identifiers),'canonical_parent_ids':np.asarray(unique_ids)}
    return result,arrays
