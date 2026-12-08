"""Development-only E2 sample-size and L2 controls with the original outer folds."""
from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss,roc_auc_score
from statistics24 import features,linear
import classify as c

b=c.FC/'runs/arch25'
dest=b/'fit_audit/results'
dest.mkdir(exist_ok=True)
for task in c.TASKS:
    rows=c.read(c.PRIVATE/(task+'.json'))
    y=np.array([r['y'] for r in rows])
    d=b/'private/E2'/task
    x=np.load(d/'features.npy',mmap_mode='r')
    for fold in range(5):
        out=dest/f'{task}-{fold}.json'
        if out.exists():continue
        with np.load(d/f'fold{fold}.npz') as z:
            tr,te,old=z['tr'],z['te'],z['test']
        rng=np.random.default_rng(1100+fold)
        strata={}
        for i in tr:strata.setdefault((rows[i]['site'],int(y[i])),[]).append(i)
        buckets=[rng.permutation(v) for v in strata.values()]
        results=[]
        for frac in (.25,.5,1.):
            sub=np.sort(np.concatenate([v[:max(1,round(frac*len(v)))] for v in buckets]))
            a,h=features(x,sub,te,False)
            for strength in ([1.] if frac<1 else [.01,1.,100.]):
                model=LogisticRegression(C=strength,max_iter=1000).fit(a,y[sub])
                pt=model.predict_proba(a)[:,1]; pv=model.predict_proba(h)[:,1]
                results.append(dict(fraction=frac,C=strength,n=len(sub),train_loss=log_loss(y[sub],pt),val_loss=log_loss(y[te],pv),train_auc=roc_auc_score(y[sub],pt),val_auc=roc_auc_score(y[te],pv)))
        p,params=linear(x,y,tr,np.r_[te,tr],c.exp.nested(rows,tr),False,False)
        np.testing.assert_allclose(old,p[:len(te),1],atol=1e-6,rtol=1e-6)
        report=dict(controls=results,replayed_original=dict(C=params['regularization'],train_loss=log_loss(y[tr],p[len(te):,1]),val_loss=log_loss(y[te],old)))
        temp=out.with_suffix('.tmp')
        temp.write_text(json.dumps(report,allow_nan=False));temp.replace(out)
        print(task,fold,flush=True)
