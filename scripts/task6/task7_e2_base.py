"""Power264 mixed-site baselines with shared development folds and training-only C/threshold."""
from pathlib import Path
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import dev20_h1 as h
from dev20_fullwidth import run
R=Path('/root/autodl-tmp/fc/runs')

def raw():
    job=R/'task6-dev20-full'
    _,rows=h.roster(job,'adhd',False)
    sites=h.read(Path(__file__).with_name('sites.private.json'))
    rows=[r for r in rows if sites[r['key']] in ('PKU','KKI')]
    ix=np.arange(len(rows));assert len(ix)==277
    ids=np.array([r['key'] for r in rows]);groups=np.array([sites[k] for k in ids])
    y=np.array([r['y'] for r in rows]);folds=np.array([r['fold'] for r in rows])
    data=R.parent/'data';idx=data/'task21_scale/v21/index.private.json'
    assert h.digest(idx.read_bytes())=='eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6'
    entries={r['dataset']+'/'+r['id']:r for r in h.read(idx)}
    x=[]
    for key in ids:
        entry=entries[key];p=data/'coordinate_v2_task17/revision-6ibr87eg'/entry['cache']
        assert h.digest(p.read_bytes())==entry['sha256']
        with np.load(p,allow_pickle=False) as z:
            fc=z['fc_Power264'];assert fc.shape==(264,264) and z['valid_Power264'].all()
            x.append(fc[np.triu_indices(264,1)])
    x=np.stack(x); dest=job/'task7-E2-raw/adhd';dest.mkdir(parents=True,exist_ok=True)
    for fold in range(5):
        tr,te=ix[folds!=fold],ix[folds==fold]; oof={c:np.zeros(len(y)) for c in h.CS};logs=[]
        for k,(a,b) in enumerate(h.inner_partition(tr,y,ids)+[(tr,te)]):
            left,right,_,_=h.coordinates(x,ix,np.ones(len(ix)),a,b)
            if k==3:
                best=max(h.CS,key=lambda c:roc_auc_score(y[tr],oof[c][tr]));cut=h.threshold(y[tr],oof[best][tr])
            for c in ([best] if k==3 else h.CS):
                m=LogisticRegression(C=c,class_weight='balanced',solver='newton-cholesky',max_iter=2000,tol=1e-8).fit(left,y[a])
                prob=m.predict_proba(right)[:,1];logs.append(dict(k=k,C=c,fit=h.metrics(y[a],m.predict_proba(left)[:,1],.5),eval=h.metrics(y[b],prob,.5)))
                if k<3:oof[c][b]=prob
        summary=dict(**h.metrics(y[te],prob,cut),fold=fold,C=best)
        wins=pairs=0
        for site in ('KKI','PKU'):
            j=groups[te]==site;yy=y[te][j];n=int(yy.sum()*(len(yy)-yy.sum()))
            wins+=n*roc_auc_score(yy,prob[j]);pairs+=n
        summary.update(within_site_AUC=wins/pairs)
        h.write(dest/f'fold{fold}.private.json',dict(summary=summary,ids=ids[te].tolist(),prob=prob.tolist(),y=y[te].tolist(),cut=cut,curves=logs))
    h.write(dest/'done.json',dict(folds=5,n=277))

if __name__=='__main__':
    os.umask(0o077)
    with threadpool_limits(limits=1):
        for tag in ('full','base1e-4-2L'):
            job=R/('task6-dev20-'+tag)
            os.environ['E1_CHECKPOINT_SHA']=h.read(job/'feature-status/adhd-binding.json')['checkpoint_sha256']
            run('adhd',job,True,within=True)
        raw()
