"""Frozen V2 knowledge readouts. Main comparison uses matched spatial alternatives with identical reliability weights."""
import argparse
import concurrent.futures
import fcntl
import os
import sys
import time
import traceback
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from pathlib import Path
from maps import FEATURES, NULLS, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(FEATURES))
import dev20_h1 as h
from fullwidth_compare import METRICS, metrics, resampled

CHECKPOINT='2d8ef0abf954a911e7f314de8dfff6c64157f13d51f32cad47faddcd954a4981'
SIZES={'ucla':171,'asd':757,'adhd':416}


def load(task):
    assert sha(FEATURES/'manifest.json')=='39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66'
    assert sha(FEATURES/'dev20_h1.py')=='15534145539507fa43235e4a03ade5ce7e8f83547f114122ed93e307c8f56e97'
    assert h.read(FEATURES/'feature-status'/f'{task}-binding.json')['checkpoint_sha256']==CHECKPOINT
    _,rows=h.roster(FEATURES,task,False)
    keys=np.array([row['key'] for row in rows])
    y=np.array([row['y'] for row in rows])
    folds=np.array([row['fold'] for row in rows])
    assert len(rows)==SIZES[task]
    x,owner,support,signature=h.source_bank(FEATURES,rows)
    assert signature==h.read(FEATURES/'results'/task/'done.json')['bank_sha256']
    starts=np.unique(owner,return_index=True)[1]
    count=np.add.reduceat(support.astype(int),starts,axis=0)
    means=np.add.reduceat(x.transpose(1,0,2),starts,axis=0)
    means/=count.clip(1)[:,:,None]
    return keys,y,folds,means,count>0,signature


def pool(means,covered,w):
    out=np.empty((len(means),len(w),means.shape[-1]),np.float32)
    for start in range(0,len(means),24):
        sub=slice(start,start+24)
        weights=np.broadcast_to(w,(len(means[sub]),*w.shape))*covered[sub,None,:]
        denom=weights.sum(2,keepdims=True)
        weights=np.divide(weights,denom,out=np.zeros_like(weights),where=denom>0)
        out[sub]=weights.astype(np.float32)@means[sub]
    return out


def coords(gram,tr,ev):
    # Equivalent to train-only centering and RMS normalization of the original vector.
    g=gram[np.ix_(tr,tr)]
    avg=g.mean(0)
    centered=g-avg[None,:]-avg[:,None]+avg.mean()
    cross=gram[np.ix_(ev,tr)]
    cross=cross-avg[None,:]-cross.mean(1,keepdims=True)+avg.mean()
    scale=max(float(np.trace(centered)/len(tr)),1e-12)
    eig,u=np.linalg.eigh(centered/scale)
    keep=eig>max(1.,eig[-1])*1e-12
    assert keep.any()
    root=np.sqrt(eig[keep])
    return u[:,keep]*root,(cross/scale@u[:,keep])/root


def fit_fold(gram,ids,y,folds,fold):
    tr,te=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
    oof={c:np.full(len(y),np.nan) for c in h.CS}
    trace=[]
    for k,(a,b) in enumerate(h.inner_partition(tr,y,ids)+[(tr,te)]):
        left,right=coords(gram,a,b)
        if k==3:
            best=max(h.CS,key=lambda c:roc_auc_score(y[tr],oof[c][tr]))
            cut=h.threshold(y[tr],oof[best][tr])
        for c in ([best] if k==3 else h.CS):
            lr=LogisticRegression(C=c,max_iter=2000,tol=1e-8)
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                try:
                    lr.fit(left,y[a])
                except ConvergenceWarning:
                    # Same L2 objective, candidates and stopping tolerance; independent optimization.
                    lr=LogisticRegression(C=c,solver='newton-cg',max_iter=2000,tol=1e-8)
                    lr.fit(left,y[a])
            p=lr.predict_proba(right)[:,1]
            trace.append(dict(split=k,C=c,solver=lr.solver,steps=int(lr.n_iter_[0]),fit=h.metrics(y[a],lr.predict_proba(left)[:,1],.5),
                              assessed=h.metrics(y[b],p,.5)))
            if k<3:oof[c][b]=p
    return dict(fold=fold,ids=ids[te].tolist(),y=y[te].tolist(),prob=p.tolist(),C=best,cut=cut,trace=trace)


def summarize(dest,binding,folds,y,keys):
    methods=['real_r','real_uniform']+[f'null_{i:02d}' for i in range(1,NULLS+1)]
    probs={}
    for name in methods:
        probs[name]=np.full(len(y),np.nan)
        for fold in range(5):
            r=h.read(dest/name/f'fold{fold}.private.json')
            te=folds==fold
            assert r['binding']==binding and r['ids']==keys[te].tolist() and r['y']==y[te].tolist()
            probs[name][te]=r['prob']
    rng=np.random.default_rng(11)
    boot=np.zeros((len(methods),2000,4))
    points=np.zeros((len(methods),4))
    for fold in range(5):
        ix=folds==fold
        lab=y[ix]; neg,pos=(np.flatnonzero(lab==i) for i in (0,1))
        ns,ps=(rng.integers(len(a),size=(2000,len(a))) for a in (neg,pos))
        nc,pc=(np.stack([(s==i).sum(1) for i in range(s.shape[1])],axis=1) for s in (ns,ps))
        sam=np.column_stack((neg[ns],pos[ps]))
        for j,k in enumerate(methods):
            p=probs[k][ix]
            points[j]+=metrics(lab,p)/5
            boot[j]+=resampled(lab,p,sam,nc,pc)/5
    result=dict(binding=binding,people=len(y),scores={m:dict(zip(METRICS,p)) for m,p in zip(methods,points)},paired={})
    for label,target,bt in [('mean_null',points[2:].mean(0),boot[2:].mean(0)),('real_uniform',points[1],boot[1])]:
        result['paired']['real_r_minus_'+label]={m:dict(delta=points[0,i]-target[i],ci95=np.quantile(boot[0,:,i]-bt[:,i],[.025,.975]).tolist()) for i,m in enumerate(METRICS)}
    result['spatial_null_aucs_at_or_above_real']=int(np.sum(points[2:,0]>=points[0,0]))
    h.write(dest/'aggregate.json',result)


def run(task,smoke):
    dest=HERE/('smoke' if smoke else 'formal')/task
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def state(phase,**kw):h.write(dest/'status.json',dict(phase=phase,time=time.time(),pid=os.getpid(),**kw))
    try:
        state('loading')
        ids,y,folds,means,support,bank=load(task)
        audit=h.read(HERE/'audit.json')
        assert sha(HERE/'maps.npz')==audit['map_sha']
        with np.load(HERE/'maps.npz') as a:maps,r=a['maps'],a['r']
        binding=dict(checkpoint=CHECKPOINT,bank=bank,maps=audit['map_sha'],source=sha(HERE/'readout.py'),task=task)
        for i,w in enumerate(maps[:2] if smoke else maps):
            variants=[('real_r' if i==0 else f'null_{i:02d}',r)]
            if i==0:variants.append(('real_uniform',np.ones_like(r)))
            needed=range(1 if smoke else 5)
            if all((dest/name/f'fold{fold}.private.json').exists() for name,_ in variants for fold in needed):continue
            z=pool(means,support,w)
            for name,weight in variants:
                v=(z*weight.astype(np.float32)[None,:,None]).reshape(len(y),-1).astype(float)
                gram=v@v.T
                if smoke:
                    tr=np.flatnonzero(folds!=0); te=np.flatnonzero(folds==0)
                    a,b,_,_=h.coordinates(v,np.arange(len(v)),np.ones(len(v)),tr,te)
                    c,d=coords(gram,tr,te)
                    np.testing.assert_allclose(c@c.T,a@a.T,atol=1e-7)
                    np.testing.assert_allclose(d@c.T,b@a.T,atol=1e-7)
                del v
                for fold in needed:
                    path=dest/name/f'fold{fold}.private.json'
                    state('fitting',map=name,fold=fold,complete=len(list(dest.glob('*/fold*.private.json'))))
                    if not path.exists(): h.write(path,dict(binding=binding,**fit_fold(gram,ids,y,folds,fold)))
                    out=h.read(path)
                    assert out['binding']==binding and out['ids']==ids[folds==fold].tolist()
            del z
        if not smoke:summarize(dest,binding,folds,y,ids)
        state('complete',complete=len(list(dest.glob('*/fold*.private.json'))),people=len(ids))
    except Exception:
        state('failed',reason=traceback.format_exc())
        raise


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        if args.smoke:run('ucla',True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool_:
                jobs=[pool_.submit(run,task,False) for task in SIZES]
                for job in jobs:job.result()
