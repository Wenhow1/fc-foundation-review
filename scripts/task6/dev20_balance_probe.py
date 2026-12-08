"""Targeted H1 R diagnostic, retaining original fold-specific C and the original PCA."""
import argparse
import os
from pathlib import Path
import csv
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import dev20_h1 as h

def run(job,task):
    manifest,rows=h.roster(job,task,False)
    out=job/'balance-probe'/task
    out.mkdir(exist_ok=True,parents=True)
    x,owner,support,sha=h.source_bank(job,rows)
    assert sha==h.read(job/'results'/task/'done.json')['bank_sha256']
    y=np.array([r['y'] for r in rows])
    groups=np.array([r['key'] for r in rows])
    folds=np.array([r['fold'] for r in rows])
    refs={int(r['fold']):r for r in csv.DictReader((job/'results'/task/'fold_metrics.csv').open()) if r['fusion']=='R'}
    summary=[]
    for fold in range(5):
        tr,te=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
        c=float(refs[fold]['C'])
        oof=np.full(len(rows),np.nan)
        for k,(a,b) in enumerate(h.inner_partition(tr,y,groups)+[(tr,te)]):
            path=out/f'fold{fold}-{k}.private.json'
            if path.exists():
                rec=h.read(path)
                assert rec['C']==c and rec['train']==groups[a].tolist() and rec['eval']==groups[b].tolist()
            else:
                z,ids,mask,_=h.transformed_views(x,owner,support,a,b)
                v,owners,w=h.representations(z,ids,mask,'R')
                left,right,ia,ib=h.coordinates(v,owners,w,a,b)
                assert np.array_equal(owners[ia],a) and np.array_equal(owners[ib],b)
                if k==3:
                    origin=LogisticRegression(C=c,max_iter=2000,tol=1e-8).fit(left,y[a])
                    verify=origin.predict_proba(right)[:,1]
                    assert abs(roc_auc_score(y[b],verify)-float(refs[fold]['AUC']))<1e-7
                    assert abs(np.mean((verify>=.5)==y[b])-float(refs[fold]['ACC_05']))<1e-10
                model=LogisticRegression(C=c,class_weight='balanced',max_iter=2000,tol=1e-8).fit(left,y[a])
                assert model.n_iter_[0]<2000
                train_p=model.predict_proba(left)[:,1];p=model.predict_proba(right)[:,1]
                rec=dict(C=c,task=task,fold=fold,inner=k,train=groups[a].tolist(),eval=groups[b].tolist(),
                         y=y[b].tolist(),probability=p.tolist(),train_probability=train_p.tolist(),
                         train_metrics=h.metrics(y[a],train_p,.5),eval_metrics=h.metrics(y[b],p,.5),
                         model='balanced-original-full-H1-R',seed=11,solver_iterations=int(model.n_iter_[0]))
                h.write(path,rec)
            if k<3:oof[b]=rec['probability']
        cutoff=h.threshold(y[tr],oof[tr])
        assert np.isfinite(oof[tr]).all()
        summary.append(dict(task=task,fold=fold,C=c,cutoff=cutoff,**h.metrics(y[te],rec['probability'],cutoff)))
        h.table(out/'folds.csv',summary)
    h.write(out/'done.json',dict(task=task,folds=5,n=len(rows),manifest=manifest['development_sha256'],bank=sha))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=('asd','adhd','ucla'));p.add_argument('job',type=Path)
    a=p.parse_args();os.umask(0o077)
    with threadpool_limits(limits=2):run(a.job,a.task)
