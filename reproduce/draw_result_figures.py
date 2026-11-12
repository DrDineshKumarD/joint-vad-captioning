"""Publication plots from pinned aggregate metrics, without model inference."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
P=ROOT
(P/'figures').mkdir(exist_ok=True)
D=json.loads((P/'results/normalized_results.json').read_text())
DIAG=json.loads((P/'results/caption_diagnostic_values.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
    'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7.5,
    'ytick.labelsize':7.5,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6})
BLUE='#2465a2'; RED='#c6532d'; GREY='#87939c'; GREEN='#39836d'
manifest=[]

def get(study,view,arm,endpoint,contrast=False):
    rows=D['contrast_rows' if contrast else 'metric_rows']
    m=[x for x in rows if x['study']==study and x['view']==view and x['endpoint']==endpoint and (contrast or x['arm']==arm)]
    assert len(m)==1,(study,view,arm,endpoint,len(m))
    return m[0]

def save(fig,name,rows,meaning):
    for ext in ['pdf','png','svg']:
        fig.savefig(P/'figures'/f'{name}.{ext}',dpi=230)
    plt.close(fig)
    manifest.append(dict(name=name,meaning=meaning,source_rows=rows,
        pdf_sha256=hashlib.sha256((P/'figures'/f'{name}.pdf').read_bytes()).hexdigest(),
        numeric_operation='Unit conversion only; no model metrics recomputed.'))

# A compact re-layout of the existing effect figure retains every original contrast.
fig,axes=plt.subplots(1,2,figsize=(6.45,2.65),gridspec_kw={'width_ratios':[.85,1.15]})
fig.subplots_adjust(left=.2,right=.98,bottom=.2,top=.85,wspace=.86)
used=[]
for ax,items,ys in [
 (axes[0],[('Validation: video','source_validation_fixed12','validation_318','video_roc_auc'),
           ('Sparse test: video','source_sparse_fixed12_followup','official_290','video_roc_auc'),
           ('Dense test: frame','source_dense_fixed12_followup','official_290','frame_roc_auc')],[.5,2.5,4.5]),
 (axes[1],[('Ped1 (supp.)','ped1_supplementary','observed_36','frame_roc_auc'),
           ('Ped2','ped2_transfer','official_target','frame_roc_auc'),
           ('Avenue','avenue_transfer','official_target','frame_roc_auc'),
           ('ShanghaiTech','shanghaitech_transfer','official_target','frame_roc_auc'),
           ('UBnormal','ubnormal_transfer','official_target','frame_roc_auc'),
           ('XD: legacy PR','xd_source_screened737_transfer','screened737_legacy','legacy_trapezoidal_pr_auc')],list(range(6)))]:
    for y,(label,study,view,metric) in zip(ys,items):
        r=get(study,view,None,metric,True);used.append(r)
        lo,hi=np.array(r['conditional_95_interval'])*100
        ax.plot([lo,hi],[y,y],c=BLUE,lw=1.4);ax.plot(r['mean']*100,y,'o',c=BLUE,ms=4)
    ax.set_yticks(ys,[x[0] for x in items]);ax.set_ylim(5.6,-.6)
    ax.axvline(0,c=GREY,ls='--',lw=.8);ax.grid(axis='x',alpha=.18)
    ax.set_xlabel('D - B (percentage points)')
axes[0].set_xlim(-3.5,1);axes[1].set_xlim(-10.5,13)
axes[0].set_title('(a) Source ROC endpoints',loc='left',fontsize=8.3)
axes[1].set_title('(b) Fixed-source transfer',loc='left',fontsize=8.3)
save(fig,'figure_3_caption_input_contrasts',used,'Compact layout of all nine original conditional primary contrasts; endpoints and supports remain distinct.')

# Descriptive complete-system comparison, preserving all three fitted seeds.
fig,axes=plt.subplots(1,2,figsize=(6.45,2.15))
fig.subplots_adjust(left=.075,right=.985,bottom=.22,top=.84,wspace=.35)
used=[]
for ax,endpoint,title in zip(axes,['frame_roc_auc','frame_average_precision'],['(a) Frame ROC-AUC','(b) Frame average precision']):
    for i,(name,c) in enumerate([('RTFM',GREY),('B',BLUE),('D',RED)]):
        r=get('rtfm_native_i3d_three_seed','official_290','primary_terminal','ROC_AUC' if 'roc' in endpoint else 'average_precision') if name=='RTFM' else get('source_dense_fixed12_followup','official_290',name,endpoint)
        ax.errorbar(i,r['mean']*100,yerr=r['sample_sd']*100,color=c,marker='o',capsize=4,ms=5,lw=1.5,zorder=3)
        ax.scatter(np.array([i-.09,i,i+.09]),np.array(r['seed_values'])*100,c=c,s=14,alpha=.65,zorder=4)
        used.append(r)
    ax.set_xticks([0,1,2],['RTFM\nadaptation','Joint B','Joint D'])
    ax.set_ylabel('Metric (%)');ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.18)
    ax.set_xlim(-.45,2.45)
    ax.set_ylim((69,86) if 'roc' in endpoint else (12,25))
save(fig,'figure_4_rtfm_seed_comparison',used,'Means and sample SD with individual seeds; systems differ in features and budget, no causal caption comparison.')

# Secondary average precision results. Do not substitute these for ROC primaries.
targets=[('ped1_supplementary','observed_36','Ped1'),('ped2_transfer','official_target','Ped2'),
 ('avenue_transfer','official_target','Avenue'),('shanghaitech_transfer','official_target','ShanghaiTech'),
 ('ubnormal_transfer','official_target','UBnormal'),('xd_source_screened737_transfer','screened737_native','XD: native 737')]
fig,axes=plt.subplots(1,2,figsize=(6.45,2.45),gridspec_kw={'width_ratios':[1.05,1]})
fig.subplots_adjust(left=.18,right=.975,bottom=.2,top=.85,wspace=.4)
used=[]
for i,(study,view,label) in enumerate(targets):
    metric='native_average_precision' if study.startswith('xd_') else 'frame_average_precision'
    for arm,offset,c in [('B',-.13,BLUE),('D',.13,RED)]:
        r=get(study,view,arm,metric);used.append(r)
        axes[0].errorbar(100*r['mean'],i+offset,xerr=100*r['sample_sd'],fmt='o',color=c,capsize=2,ms=3.5,lw=1)
    r=get(study,view,None,metric,True);used.append(r)
    low,high=np.array(r['conditional_95_interval'])*100;m=r['mean']*100
    axes[1].plot([low,high],[i,i],color=RED,lw=1.5)
    axes[1].plot(m,i,'o',color=RED,ms=4)
for ax in axes:
    ax.set_ylim(5.6,-.6);ax.grid(axis='x',alpha=.18)
axes[0].set_yticks(range(6),[x[2] for x in targets]);axes[1].set_yticks(range(6),[])
axes[0].set(xlim=(20,100),xlabel='AP (%)');axes[1].set(xlim=(-11,13),xlabel='D - B (percentage points)')
axes[1].axvline(0,c=GREY,lw=.8,ls='--')
axes[0].set_title('(a) Means and sample SD',loc='left');axes[1].set_title('(b) Conditional 95% intervals',loc='left')
axes[0].plot([],[],color=BLUE,marker='o',label='B');axes[0].plot([],[],color=RED,marker='o',label='D')
axes[0].legend(loc='lower right',frameon=False,ncol=2,fontsize=7)
save(fig,'figure_5_secondary_AP',used,'All six targets, secondary AP; XD native support distinct; intervals condition on fitted seeds.')

# Correlated support/endpoint sensitivities, with separate axes per dataset.
sets=[('UCF: dense frame ROC',[
 ('Official 290','source_dense_fixed12_followup','official_290','frame_roc_auc'),
 ('Canonical 289','source_dense_fixed12_followup','canonical_289','frame_roc_auc')]),
 ('Ped1: frame ROC',[
 ('Observed 36','ped1_supplementary','observed_36','frame_roc_auc'),
 ('Clean 35','ped1_supplementary','clean_35','frame_roc_auc')]),
 ('XD: screened 737',[
 ('Legacy PR area','xd_source_screened737_transfer','screened737_legacy','legacy_trapezoidal_pr_auc'),
 ('Native PR area','xd_source_screened737_transfer','screened737_native','native_trapezoidal_pr_auc'),
 ('Native AP','xd_source_screened737_transfer','screened737_native','native_average_precision')])]
fig,axes=plt.subplots(1,3,figsize=(6.45,2.1));fig.subplots_adjust(left=.005,right=.98,bottom=.25,top=.78,wspace=.48)
used=[]
for ax,(title,items),limits in zip(axes,sets,[(-3.5,.5),(-6.5,3),(-.5,4)]):
    for i,(label,study,view,metric) in enumerate(items):
        r=get(study,view,None,metric,True);used.append(r)
        lo,hi=np.array(r['conditional_95_interval'])*100
        ax.plot([lo,hi],[i,i],c=BLUE,lw=1.8);ax.plot(r['mean']*100,i,'o',c=BLUE,ms=4)
        ax.text(.02,i+.23,label,transform=ax.get_yaxis_transform(),fontsize=7,va='top')
    ax.axvline(0,c=GREY,ls='--',lw=.8);ax.set(xlim=limits,ylim=(len(items)-.5,-.8),yticks=[],xlabel='D - B (pp)')
    ax.set_title(title,loc='left',fontsize=8.2);ax.grid(axis='x',alpha=.18)
save(fig,'figure_6_support_sensitivities',used,'Correlated views and distinct endpoints; no independent replications, no pooled effect.')

# Actual saved soft/greedy-path alignment and frozen head intervention counts.
fig,axes=plt.subplots(1,2,figsize=(6.45,2.4));fig.subplots_adjust(left=.085,right=.98,bottom=.22,top=.81,wspace=.42)
colors=[BLUE,RED,GREEN]
for c,seed in zip(colors,[42,43,44]):
    model=next(m for m in DIAG['soft_greedy_alignment']['models'] if m['model_id']==f's{seed}-D')
    v=model['greedy_soft_top1_agreement_by_step']
    axes[0].plot([x['step'] for x in v],[100*x['fraction'] for x in v],marker='o',ms=3,color=c,lw=1.2,label=f'Seed {seed}')
axes[0].set(xlim=(.8,8.2),ylim=(0,105),xticks=range(1,9),xlabel='Decoding step',ylabel='Token agreement (%)')
axes[0].set_title('(a) Soft path versus greedy output',loc='left');axes[0].legend(fontsize=6.5,frameon=False)
for i,seed in enumerate([42,43,44]):
    v=DIAG['D_zero_semantic_head_interventions'][f's{seed}-D']
    axes[1].bar(i-.17,v['original_errors_corrected'],width=.3,color=BLUE,label='Errors corrected' if i==0 else '')
    axes[1].bar(i+.17,v['original_correct_decisions_broken'],width=.3,color=RED,label='Correct decisions broken' if i==0 else '')
axes[1].set(xticks=range(3),xticklabels=['42','43','44'],xlabel='D source seed',ylabel='Cases (out of 24)',ylim=(0,6.6),yticks=range(0,7,2))
axes[1].set_title('(b) Zeroing frozen semantic input',loc='left');axes[1].legend(fontsize=6.2,frameon=False,loc='upper right')
for ax in axes:ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
save(fig,'figure_7_caption_path_diagnostics',[], 'Targeted validation only; token agreement is not caption correctness; zeroing is not retraining B and can be out of distribution.')

# Full four-arm sparse test results: this historical endpoint is distinct from dense source.
fig,axes=plt.subplots(1,2,figsize=(6.45,2.1));fig.subplots_adjust(left=.085,right=.985,bottom=.22,top=.8,wspace=.36)
used=[]
for ax,endpoint,title in zip(axes,['video_roc_auc','average_precision'],['(a) Video ROC-AUC','(b) Video average precision']):
    for i,arm in enumerate('ABCD'):
        r=get('source_sparse_fixed12_followup','official_290',arm,endpoint);used.append(r)
        c=BLUE if arm in 'AB' else RED
        ax.errorbar(i,r['mean']*100,yerr=r['sample_sd']*100,color=c,marker='o',ms=4,capsize=3)
        ax.scatter(np.array([i-.08,i,i+.08]),100*np.array(r['seed_values']),s=12,c=GREY)
    ax.set(xticks=range(4),xticklabels=list('ABCD'),ylabel='Metric (%)',ylim=(93,98),xlim=(-.4,3.4))
    ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.18)
save(fig,'figure_8_sparse_source_four_arms',used,'Disclosed sparse-video follow-up, not a dense benchmark; same three fitted source seeds.')
(P/'figures/additional_figure_provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Generated',len(manifest),'additional result figures from saved measurements.')
