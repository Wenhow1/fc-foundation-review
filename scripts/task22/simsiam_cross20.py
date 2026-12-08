"""Paired cross-atlas transfer and multiview readouts for the two seed-11 encoders."""
import fcntl
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D=Path(__file__).resolve().parent
Q=D.parent
sys.path.insert(0,str(Q))

import numpy as np
from common116 import average_views, paired_draws, task_metrics
from external16.protocol import read, write
from external16.run import from_gram
from frozen_checkpoint import location
from task22.multiview_fit import atlas_dev, auc, endpoint, grid_probabilities, h, lr, native_lr, weighted_dev
from task22.multiview_readout import cohorts, connect_grams, digest, public_banks, weighted_grams
from task22.registry import OUT

MODELS=('C3-s11-half','C3ns-s11-half')
TASKS={'asd':(('CC200','AAL116'),718),'ucla':(('Power264','AAL116sphere'),171)}
PRIVATE=D/'private'/'simsiam-cross20'
STATUS=OUT/'simsiam-cross20-progress.json'


def transfer(source,target,ref):
    """Select C on source-only inner folds and then apply H1 to the target atlas."""
    gram=source@source.T
    cross=target@source.T
    y,site,fold,keys=(np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    prediction=np.full(len(y),np.nan)
    records=[]
    for k in range(5):
        train=np.flatnonzero(fold!=k)
        test=np.flatnonzero(fold==k)
        inner=[]
        p=grid_probabilities(gram,h.inner_partition(train,y,keys),y,inner)
        c=max(h.CS,key=lambda c:auc(y[train],p[c][train],site[train]))
        x,z=from_gram(gram[np.ix_(train,train)],cross[np.ix_(test,train)])
        model=lr(c).fit(x,y[train])
        prediction[test]=model.predict_proba(z)[:,1]
        records.append(dict(fold=k+1,C=c,inner=inner,train=endpoint(y[train],model.predict_proba(x)[:,1]),
                            target_outer=endpoint(y[test],prediction[test])))
    assert np.isfinite(prediction).all()
    return prediction,records


def subset(tag,task,banks,mask):
    anchor=read(Q/'common116'/tag/f'dev-{task}.private.json')
    ref={k:np.asarray(anchor['sites' if k=='site' else k])[mask].tolist()
         for k in ('keys','fold','y','site')}
    maps={}
    for a,(ix,x,support) in banks.items():
        take=mask[ix]
        assert take.sum()==sum(mask) and np.array_equal(ix[take],np.flatnonzero(mask))
        maps[a]=(np.arange(take.sum()),x[take],support[take])
    return ref,maps


def score(tag,task,banks,mask):
    ref,dual=subset(tag,task,banks,mask)
    n=len(ref['y'])
    values={}
    logs={}
    a,b=dual
    x,z=(dual[name][1].reshape(n,-1) for name in (a,b))
    for source,target,aa,bb in ((a,b,x,z),(b,a,z,x)):
        mode=f'{source}→{target}'
        values[mode],logs[mode]=transfer(aa,bb,ref)
    del x,z
    grams,available=connect_grams((dual,),(n,))
    p,logs['c']=atlas_dev(grams,available,ref,task)
    values['c']=p['c']
    x=average_views(dual,n)
    y,site,fold,keys=(np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    values['R'],_,logs['R']=native_lr(x@x.T,y,site,fold,keys,keys,np.ones(n,dtype=bool))
    del x
    values['W'],logs['W']=weighted_dev(weighted_grams(dual,n),ref)
    write(PRIVATE/f'{tag}-{task}.private.json',dict(ref=ref,logs=logs,atlas_order=list(dual),
                                                   p={k:v.tolist() for k,v in values.items()}))
    return ref,values


def main():
    os.umask(0o077)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    with (PRIVATE/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'simsiam-cross20.json').is_file():
            return
        dev,_,index,_=cohorts()
        results={}
        for task,(atlases,n) in TASKS.items():
            refs,values=[],[]
            dual_mask=None
            for tag in MODELS:
                write(STATUS,dict(state='fitting',model=tag,task=task))
                sha=digest(location(tag))
                anchor=read(Q/'common116'/tag/f'dev-{task}.private.json')
                assert anchor['keys']==[row['key'] for row in dev[task]] and anchor['checkpoint']==sha
                banks=public_banks(tag,'dev',task,dev[task],index,sha,atlases)
                mask=np.logical_and.reduce([np.isin(np.arange(len(dev[task])),b[0]) for b in banks.values()])
                assert mask.sum()==n and (dual_mask is None or np.array_equal(dual_mask,mask))
                dual_mask=mask
                ref,p=score(tag,task,banks,mask)
                refs.append(ref)
                values.append(p)
            assert refs[0]==refs[1]
            ref=refs[0]
            rows={}
            for method,a in values[0].items():
                b=values[1][method]
                scores=[task_metrics(ref,p)[:3] for p in (a,b)]
                draws=paired_draws({**ref,'p':a},{**ref,'p':b})[:,:3]
                rows[method]=dict(metrics=[m.tolist() for m in scores],delta=(scores[0]-scores[1]).tolist(),
                                  ci95=np.quantile(draws,(.025,.975),axis=0).T.tolist())
            results[task]=dict(n=n,models=MODELS,rows=rows)
            write(OUT/'simsiam-cross20.partial.json',results)
        write(OUT/'simsiam-cross20.json',results)
        write(STATUS,dict(state='complete'))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        write(STATUS,dict(state='failed',reason=type(exc).__name__))
        raise
