"""CPU-only paired readouts; participant errors/probabilities never leave the servers."""
from pathlib import Path
import json
import sys
import numpy as np
from collections import defaultdict
import os

FC=Path('/root/autodl-tmp/fc'); ROOT=FC/'runs/atlas_mask_screen'
DATA=FC/'data'
def read(p):return json.loads(p.read_text())
def write(name,value):
    f=ROOT/'reports'/name;f.parent.mkdir(exist_ok=True);tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(value,allow_nan=False,indent=2));os.replace(tmp,f)
def endpoint(num,den):
    assert np.isfinite(num).all() and np.isfinite(den).all()
    n=len(num);ix=np.random.default_rng(11).integers(n,size=(10000,n))
    return np.r_[100*(1-num.mean()/den.mean()),100*(1-num[ix].mean(1)/den[ix].mean(1))]
def compare(a,b):
    v=a-b
    return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]


def held(ep,smoke=False,extra=None):
    e=f'e{ep:02}';tag=f'e{ep}.private.npy';refs=ROOT/'private_refs'
    dirs=dict(seenV4=refs/'task32/S2'/e,seenV0=(refs if ep==10 else FC)/('task33/V0_11' if ep==10 else 'runs/task33/V0_11')/e,
              holdV4=ROOT/'holdV4/train/V4_11'/e,holdV0=ROOT/'holdV0/train/V0_11'/e)
    if smoke:dirs.update(holdV4=dirs['seenV4'],holdV0=dirs['seenV0'])
    if extra:dirs.update(extra)
    bh=DATA/'gps_baseline_v1_gpu_20261117';reference=np.load(bh/'hcp_errors.private.npy')
    den=reference[:,:,0,:];pca=reference[:,:,1,:]
    # Locate Glasser by its verified atlas-specific two-endpoint PCA score.
    expect=read(bh/'hcp_result.json')['atlas']['379']['E_percent']['PCA']
    rates=100*(1-pca.mean(0)/den.mean(0));j,=np.nonzero(np.all(np.isclose(rates,expect,atol=1e-8,rtol=0),axis=1))[0]
    h={k:np.load(d/tag) for k,d in dirs.items()};h['PCA']=pca
    panels={};counts={}
    for cell,cols in [('Glasser379',[j]),('other_HCP',[i for i in range(5) if i!=j])]:
        for i,t in enumerate(('REST1','REST2')):
            key=cell+'_'+t;counts[key]=72
            panels[key]={k:endpoint(v[:,cols,i].mean(1),den[:,cols,i].mean(1)) for k,v in h.items()}
    idxdir=DATA/'task21_scale/v21';idx=read(idxdir/'index.private.json')
    ref=read(DATA/'task18_preflight_673aac7/private/v2_baselines.private.json');ref.update(read(idxdir/'new_baselines.private.json'))
    people=defaultdict(list);yx=[];bas=[];pc=[]
    for r in idx:
        if r['split']!='validation':continue
        for a in r['atlases']+(['AAL116sphere'] if 'additional' in r else []):
            ds=r['dataset'];who=r['id'];key='|'.join((ds,who,a));b,p=ref[key];i=len(bas);bas.append(b);pc.append(np.nan if p is None else p)
            if ds=='YaleNeuroConnect' and a=='Shen268':yx.append(i)
            if a not in ('Shen268','Glasser379'):people[ds,who].append(i)
    assert len(bas)==672 and len(yx)==21 and len(people)==217
    v={k:np.load(d/'internal.private.npy') for k,d in dirs.items()};v['PCA']=np.array(pc)
    for name,groups in [('Shen268',[[i] for i in yx]),('other_v21',list(people.values()))]:
        def person(arr):return np.array([np.asarray(arr)[g].mean() for g in groups])
        b=person(bas);counts[name]=len(b)
        panels[name]={k:endpoint(person(x),b) for k,x in v.items() if np.isfinite(person(x)).all()}
    out={}
    for name,bank in panels.items():
        comps=[('holdV4','holdV0'),('seenV4','holdV4')]
        if 'PCA' in bank:comps.append(('holdV4','PCA'))
        out[name]=dict(n=counts[name],scores={k:float(v[0]) for k,v in bank.items()},
            paired={a+'-'+b:compare(bank[a],bank[b]) for a,b in comps})
    passed=all(out[p]['paired']['holdV4-holdV0'][1]>0 for p in ('Glasser379_REST2','Shen268'))
    if extra:return out
    if not smoke:write(f'hold_epoch{ep}.json',dict(panels=out,passes=bool(passed)))


def masking():
    from sklearn.metrics import roc_auc_score
    dirs={'X0':FC/'runs/task38/X0',**{a:ROOT/a/'train/X0' for a in ('mask25','mask75')}}
    # Training uses the native artifact naming contract, including the final three epoch histories.
    rest={}
    for arm,d in dirs.items():
        h=read(d/'epochs.json')['history'];assert len(h)==10
        v=[r['hcp']['E'][1] for r in h[-3:]];rest[arm]=dict(mean=float(np.mean(v)),e10=v[-1])
    allout={}
    for a in ('mask25','mask75'):
        diffs=[];out={}
        for t in ('asd','adhd','sz_cobre','sz_ucla','sz_pooled'):
            with np.load(dirs['X0']/'probes'/f'{t}.private.npz') as ref,np.load(dirs[a]/'probes'/f'{t}.private.npz') as z:
                np.testing.assert_array_equal(ref['keys'],z['keys']);np.testing.assert_array_equal(ref['y'],z['y'])
                y,p,q=z['y'],z['p'],ref['p'];rng=np.random.default_rng(24);boot=[]
                delta=roc_auc_score(y,p)-roc_auc_score(y,q)
                for _ in range(2000):
                    ix=rng.integers(len(y),size=len(y))
                    if len(np.unique(y[ix]))==2:boot.append(roc_auc_score(y[ix],p[ix])-roc_auc_score(y[ix],q[ix]))
                lo,hi=np.quantile(boot,[.025,.975]);diffs.append(delta)
                out[t]=dict(AUROC=float(roc_auc_score(y,p)),X0=float(roc_auc_score(y,q)),delta=float(delta),low=float(lo),high=float(hi))
        positive=sum(r['low']>0 for r in out.values());dg=rest[a]['mean']-rest['X0']['mean']
        allout[a]=dict(tasks=out,mean_gain=float(np.mean(diffs)),wins=positive,rest2_delta=dg,qualifies=bool(np.mean(diffs)>0 and positive>=2 and dg>=-.5))
    write('mask_decision.json',dict(rest2=rest,decisions=allout))


if __name__=='__main__':
    if sys.argv[1]=='hold':held(int(sys.argv[2]),'smoke' in sys.argv)
    else:masking()
