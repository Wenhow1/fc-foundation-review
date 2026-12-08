"""Task 7 E3. Stratified, paired low-label probes using only development features."""
from pathlib import Path
import sys,json,os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import dev20_h1 as h

SEEDS=(11,12,13,14,15)
ROOT=Path('/root/autodl-tmp/fc')
def run(job, task):
    atlas='AAL116' if task=='asd' else 'Power264'
    _,rows=h.roster(job,task,False)
    sites=h.read(Path(__file__).with_name('sites.private.json'))
    if task=='adhd':rows=[r for r in rows if sites[r['key']] in ('PKU','KKI')]
    assert len(rows)=={'asd':757,'adhd':277,'ucla':171}[task] and all(atlas in r['atlases'] for r in rows)
    idx=ROOT/'data/task21_scale/v21/index.private.json'
    assert h.digest(idx.read_bytes())=='eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6'
    lookup={r['dataset']+'/'+r['id']:r for r in h.read(idx)}
    raw=[];hidden=[]
    for r in rows:
        who=r['key'];entry=lookup[who]; p=ROOT/'data/coordinate_v2_task17/revision-6ibr87eg'/entry['cache']
        assert h.digest(p.read_bytes())==entry['sha256']
        with np.load(p,allow_pickle=False) as z:
            fc=z['fc_'+atlas];assert z['valid_'+atlas].all() and np.isfinite(fc).all()
            raw.append(fc[np.triu_indices(len(fc),1)])
        hidden.append(np.load(job/'features'/(h.digest(who.encode())+'__'+atlas+'.npy')).ravel())
    # Within a single source atlas the coverage mask is identical for every subject;
    # training-only centering in coordinates() also cancels a uniform regional offset.
    inputs=dict(raw=np.stack(raw),encoder=np.stack(hidden))
    y=np.array([r['y'] for r in rows]);ids=np.array([r['key'] for r in rows]);folds=np.array([r['fold'] for r in rows])
    ix=np.arange(len(y));weights=np.ones(len(y));folder=job/'task7-E3'/task;folder.mkdir(parents=True,exist_ok=True)
    for fold in range(5):
        train=ix[folds!=fold];test=ix[folds==fold]
        for seed in SEEDS:
            rng=np.random.default_rng(seed+fold*100)
            classes=[rng.permutation(train[y[train]==label]) for label in (0,1)]
            for frac in (.1,.25,.5,1.):
                selected=np.sort(np.concatenate([c[:max(3,round(frac*len(c)))] for c in classes]))
                for name,x in inputs.items():
                    out=folder/f'{fold}-{seed}-{frac}-{name}.private.json'
                    if out.exists():continue
                    parts=h.inner_partition(selected,y,ids)
                    scores={c:np.zeros(len(y)) for c in h.CS};hist=[]
                    for k,(a,b) in enumerate(parts+[(selected,test)]):
                        left,right,_,_=h.coordinates(x,ix,weights,a,b)
                        if k==3:
                            best=max(h.CS,key=lambda c:roc_auc_score(y[selected],scores[c][selected]))
                            cut=h.threshold(y[selected],scores[best][selected])
                        for c in ([best] if k==3 else h.CS):
                            m=LogisticRegression(C=c,class_weight='balanced',solver='newton-cholesky',max_iter=2000,tol=1e-8).fit(left,y[a])
                            prob=m.predict_proba(right)[:,1]
                            hist.append(dict(split=k,C=c,fit=h.metrics(y[a],m.predict_proba(left)[:,1],.5),evaluated=h.metrics(y[b],prob,.5)))
                            if k<3:scores[c][b]=prob
                    h.write(out,dict(train=ids[selected].tolist(),test=ids[test].tolist(),y=y[test].tolist(),p=prob.tolist(),C=best,cut=cut,
                              metrics=h.metrics(y[test],prob,cut),history=hist))
    h.write(folder/'done.json',dict(folds=5,seeds=SEEDS,ratios=[.1,.25,.5,1.],people=len(rows)))

if __name__=='__main__':
    os.umask(0o077)
    with threadpool_limits(limits=1):
        for task in ('ucla','adhd','asd'):run(Path(sys.argv[1]),task)
