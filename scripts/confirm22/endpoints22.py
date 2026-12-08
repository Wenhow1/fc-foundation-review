"""Evaluate the six fixed checkpoints and apply the published, person-paired decision."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import gps_capacity_run as old
from train22 import ROOT, PUB, DATA, atomic_json, read, config
from data import ATLAS
from gps_baseline_v1_probe import ARCH, cohort
from sklearn.metrics import roc_auc_score

SEEDS = (11,12,13)
ARMS = ('C0','C5')

def probe(tag):
    arm, seed = tag.split('_')
    c = config(arm)
    c['seed'] = int(seed)
    dest = ROOT/tag/'probe20'
    dest.mkdir(exist_ok=True)
    ck = torch.load(ROOT/tag/'epoch_020.pt',map_location='cpu',weights_only=False)
    assert ck['config']==c and ck['step']==82260
    model = old.make_model(c,'A2')
    model.load_state_dict(ck['model'])
    with patch.object(old,'model_at',return_value=model.eval().requires_grad_(False)):
        old.probe(c,dest)
    people,_,_ = cohort(ARCH)
    y,fold = [np.array([p[k] for p in people]) for k in ('y','fold')]
    scores = read(dest/'abide.json')
    assert len(people)==436 and len(scores)==4
    for atlas,score in scores.items():
        p=np.load(dest/(atlas+'_oof.private.npy'),allow_pickle=False)
        fold_auc=[roc_auc_score(y[fold==k],p[fold==k]) for k in range(5)]
        np.testing.assert_allclose(fold_auc,score['by_fold'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(np.mean(fold_auc),score['AUROC'],atol=1e-12,rtol=0)
    atomic_json(PUB/(tag+'_probe.json'),scores)

def compare(a,b,den):
    # Rows are people, columns are three seeds. Sample each person jointly for every arm/seed.
    assert a.shape==b.shape==(len(den),3) and np.isfinite([a,b]).all() and (den>0).all()
    rng=np.random.default_rng(11)
    draws=rng.integers(len(den),size=(10000,len(den)))
    delta=(a-b).mean(axis=1)
    ci=np.percentile(100*delta[draws].mean(1)/den[draws].mean(1),[2.5,97.5])
    return dict(n=len(den),C0=(100*(1-a.mean(0)/den.mean())).tolist(),C5=(100*(1-b.mean(0)/den.mean())).tolist(),
                diff=float(100*delta.mean()/den.mean()),ci=ci.tolist())

def final():
    index=read(DATA/'index.private.json')
    refs=read(Path('private/v2_baselines.private.json'))
    refs.update(read(DATA/'new_baselines.private.json'))
    groups=defaultdict(lambda:defaultdict(list))
    den=[];pca=[]
    for r in index:
        if r['split']!='validation':continue
        ds,pid=r['dataset'],r['id']
        for atlas in list(r['atlases'])+([ATLAS] if 'additional' in r else []):
            group='HCP' if ds.startswith('HCP-') else 'non-HCP'
            base,pc=refs['|'.join([ds,pid,atlas])]
            keys=['all',group,ds+'/'+atlas]
            if pc is not None:keys+=['PCA-eligible/'+group,'PCA-eligible/all']
            for key in keys:groups[key][ds,pid].append(len(den))
            den.append(base);pca.append(np.nan if pc is None else pc)
    den,pca=map(np.asarray,(den,pca))
    assert len(den)==672 and len(groups['all'])==217
    hbase=np.load(old.V1/'hcp_errors.private.npy')[:,:,0,:].mean(1)
    result={}
    for ep in (10,15,20):
        h={};v={}
        for arm in ARMS:
            dirs=[ROOT/f'{arm}_{seed}'/f'e{ep:02}' for seed in SEEDS]
            h[arm]=np.stack([np.load(d/f'e{ep}.private.npy').mean(1) for d in dirs],-1)
            v[arm]=np.stack([np.load(d/'internal.private.npy') for d in dirs],-1)
        entries={f'REST{j+1}':compare(h['C0'][:,j],h['C5'][:,j],hbase[:,j]) for j in range(2)}
        for key,by_person in groups.items():
            def collapse(x):return np.array([x[ind].mean(axis=0) for ind in by_person.values()])
            base,pc=collapse(den),collapse(pca)
            row=compare(collapse(v['C0']),collapse(v['C5']),base)
            row['PCA']=float(100*(1-pc.mean()/base.mean())) if np.isfinite(pc).all() else None
            entries[key]=row
        result[ep]=entries
    flags={tag:read(PUB/(tag+'_epochs.json'))['flags'] for tag in [f'{a}_{s}' for a in ARMS for s in SEEDS]}
    veto=any({'drop_gt5','final_below_pca'} & set(flags[f'C5_{s}']) for s in SEEDS)
    p=result[20]['REST2']
    wins=p['ci'][0]>0 or (p['ci'][0]<=0<=p['ci'][1] and p['diff']>=-.5 and result[20]['all']['ci'][0]>0)
    anchor=Path(__file__).with_name('abide_anchor.tsv')
    if not anchor.exists():anchor=Path(__file__).resolve().parents[2]/'reports/v2_closeout/abide.tsv'
    abide=list(csv.DictReader(anchor.open(),delimiter='\t'))
    for r in abide:
        for arm in ARMS:r[arm]=read(PUB/(arm+'_'+r['seed']+'_probe.json'))[r['atlas']]['AUROC']
    atomic_json(PUB/'final.json',dict(scores=result,flags=flags,selected='C5' if wins and not veto else 'C0',abide=abide))
if __name__=='__main__':
    if sys.argv[1]=='probe':probe(sys.argv[2])
    else:final()
