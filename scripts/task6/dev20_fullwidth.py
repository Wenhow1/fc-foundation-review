"""Matched R-fusion readout without truncating the regional coordinates."""
import csv
import fcntl
import os
from pathlib import Path
import sys
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import dev20_h1 as h

JOB = Path('/root/autodl-tmp/fc/runs/task6-dev20-full')


def run(task, job=JOB, balanced=False, within=False):
    dest=job/('task7-E1' if balanced else 'region-width-check')/task
    if within:dest=job/'task7-E2'/task
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest,rows=h.roster(job,task,False)
    if within:
        sites=h.read(Path(__file__).with_name('sites.private.json'))
        rows=[dict(r,site=sites[r['key']],atlases=['Power264']) for r in rows if sites[r['key']] in ('PKU','KKI')]
        assert task=='adhd' and len(rows)==277
    x,owner,support,signature=h.source_bank(job,rows)
    previous=job/'results'/task/'done.json'
    if (previous.exists() and not within) or not balanced:
        assert signature==h.read(previous)['bank_sha256']
    if balanced:
        binding=h.read(job/'feature-status'/(task+'-binding.json'))
        assert binding['config']['cohort'] in ('design-clean','design-abcd')
        assert binding['checkpoint_sha256']==os.environ['E1_CHECKPOINT_SHA']
        assert within or h.read(job/'feature-status'/(task+'-progress.json'))['selected_views']==len(owner)
    y=np.array([r['y'] for r in rows])
    keys=np.array([r['key'] for r in rows])
    folds=np.array([r['fold'] for r in rows])
    ids=np.arange(len(rows))
    starts=np.unique(owner,return_index=True)[1]
    coverage=np.add.reduceat(support.astype(int),starts,axis=0)
    person_mean=np.add.reduceat(x.transpose(1,0,2),starts,axis=0)
    person_mean/=np.maximum(coverage,1)[:,:,None]
    present=coverage>0
    summaries=[]
    for fold in range(5):
        tr,te=ids[folds!=fold],ids[folds==fold]
        result=dest/f'fold{fold}.private.json'
        if result.exists():
            old=h.read(result)
            assert old['ids']==keys[te].tolist() and old['bank']==signature
            summaries.append(old['summary']);continue
        curves=[];oof={c:np.full(len(y),np.nan) for c in h.CS}
        for k,(a,b) in enumerate(h.inner_partition(tr,y,keys)+[(tr,te)]):
            train_views=np.isin(owner,a)
            # Same training-view regional mean as H1 PCA; unsupported locations stay zero.
            masks=support[train_views]
            mean=x[:,train_views].sum(axis=1,dtype=np.float64)/masks.sum(axis=0).clip(1)[:,None]
            v=(person_mean-mean.astype(np.float32))*present[:,:,None]
            left,right,ia,ib=h.coordinates(v.reshape(len(y),-1),ids,np.ones(len(y)),a,b)
            assert np.array_equal(ia,a) and np.array_equal(ib,b)
            if k==3:
                best=max(h.CS,key=lambda c:roc_auc_score(y[tr],oof[c][tr]))
                cut=h.threshold(y[tr],oof[best][tr])
            for c in ([best] if k==3 else h.CS):
                model=LogisticRegression(C=c,max_iter=2000,tol=1e-8,class_weight='balanced' if balanced else None,solver='newton-cholesky' if balanced else 'lbfgs')
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning);model.fit(left,y[a])
                probs=model.predict_proba(right)[:,1]
                curves.append(dict(split=k,C=c,solver_steps=int(model.n_iter_[0]),
                                   fit=h.metrics(y[a],model.predict_proba(left)[:,1],.5),
                                   assessed=h.metrics(y[b],probs,.5)))
                if k<3:oof[c][b]=probs
        summary=dict(task=task,fold=fold,C=best,**h.metrics(y[te],probs,cut))
        if balanced:
            for tag in ('05','youden'):
                summary['BA_'+tag]=(summary['SEN_'+tag]+summary['SPE_'+tag])/2
            summary['youden_threshold']=float(cut)
        if within:
            sites=np.array([r['site'] for r in rows])[te]
            total=0;wins=0.
            for site in np.unique(sites):
                select=sites==site
                labels=y[te][select]
                pairs=labels.sum()*(len(labels)-labels.sum())
                if pairs:
                    wins+=pairs*roc_auc_score(labels,probs[select]);total+=pairs
            summary['within_site_AUC']=float(wins/total)
        h.write(result,dict(ids=keys[te].tolist(),y=y[te].tolist(),prob=probs.tolist(),fusion='R',seed=binding['config']['seed'] if balanced else 11,
                            bank=signature,source=h.digest(Path(__file__).read_bytes()),cut=cut,summary=summary,
                            curves=curves))
        summaries.append(summary)
    h.table(dest/'fold_metrics.csv',summaries)
    h.write(dest/'done.json',dict(n=len(y),folds=5,dim=1024,bank_sha256=signature,manifest=manifest['development_sha256']))


if __name__=='__main__':
    os.umask(0o077)
    with threadpool_limits(limits=2):
        if len(sys.argv)==3:
            run(sys.argv[1],Path(sys.argv[2]),balanced=True)
        else:
            run(sys.argv[1])
