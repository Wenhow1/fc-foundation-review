"""Fold-local probability weighting and AAL116 representation weighting."""
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common116 import ATLAS_ORDER, native_lr
from external16.run import from_gram, score_grid
from native import auc, h


def lr(c, intercept=True):
    return LogisticRegression(class_weight='balanced', solver='newton-cholesky', C=c,
                              fit_intercept=intercept, max_iter=2000, tol=1e-8)


def endpoint(y,p):
    assert len(y)==len(p) and len(y)>0
    return dict(n=len(y),loss=float(log_loss(y,p,labels=[0,1])),
                auc=float(roc_auc_score(y,p)) if np.unique(y).size==2 else None)


def gram_predict(gram, train, test, y, c, fit_record=None):
    x,z=from_gram(gram[np.ix_(train,train)],gram[np.ix_(test,train)])
    model=lr(c).fit(x,y[train])
    if fit_record is not None:
        fit_record.update(C=c,train=endpoint(y[train],model.predict_proba(x)[:,1]))
    return model.predict_proba(z)[:,1]


def grid_probabilities(gram, splits, y, records=None):
    probs={c:np.full(len(y),np.nan) for c in h.CS}
    for i,(train,test) in enumerate(splits,1):
        x,z=from_gram(gram[np.ix_(train,train)],gram[np.ix_(test,train)])
        for c,p in probs.items():
            model=lr(c).fit(x,y[train])
            p[test]=model.predict_proba(z)[:,1]
            if records is not None:
                records.append(dict(split=i,C=c,train=endpoint(y[train],model.predict_proba(x)[:,1]),
                                    validation=endpoint(y[test],p[test])))
    return probs


def priority(matrix, atlas_order, task):
    out=np.full(len(matrix),np.nan)
    for name in ATLAS_ORDER[task]:
        if name in atlas_order:
            p=matrix[:,atlas_order.index(name)]
            take=~np.isfinite(out)&np.isfinite(p)
            out[take]=p[take]
    assert np.isfinite(out).all()
    return out


def probability_weighting(inner, y, test, atlases):
    """Fit a distinct available-view subset using all eligible OOF rows."""
    available=np.isfinite(test)
    patterns,inverse=np.unique(available,axis=0,return_inverse=True)
    out=np.full(len(test),np.nan)
    weights=[]
    for i,pattern in enumerate(patterns):
        hold=inverse==i
        assert pattern.any()
        if pattern.sum()==1:
            out[hold]=test[hold][:,pattern].ravel()
            continue
        train=np.isfinite(inner[:,pattern]).all(axis=1)
        assert set(y[train])=={0,1}
        model=lr(1.,intercept=False).fit(inner[train][:,pattern],y[train])
        out[hold]=model.predict_proba(test[hold][:,pattern])[:,1]
        weights.append(dict(atlases=[a for a,take in zip(atlases,pattern) if take],
                            coefficients=model.coef_[0].tolist(),n=int(train.sum()),
                            train_oof=endpoint(y[train],model.predict_proba(inner[train][:,pattern])[:,1])))
    assert np.isfinite(out).all()
    return out,weights


def atlas_dev(grams, availability, ref, task):
    atlases=tuple(grams)
    y,site,fold,keys=(np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    heads=[native_lr(grams[a],y,site,fold,keys,keys,availability[a]) for a in atlases]
    raw=np.column_stack([r[0] for r in heads])
    c=np.full(len(y),np.nan)
    weights={}
    for k in range(5):
        test=fold==k
        c[test],combination=probability_weighting(
            np.column_stack([r[1][k] for r in heads]),y,raw[test],atlases)
        weights[str(k+1)]=dict(weights=combination,outer=endpoint(y[test],c[test]))
    return dict(b=priority(raw,atlases,task),c=c),dict(
        stack=weights,atlas_h1={a:r[2] for a,r in zip(atlases,heads)})


def external_selection(gram, y, site, fold, available, task, records=None):
    ids=np.flatnonzero(available)
    splits=[(ids[fold[ids]!=k],ids[fold[ids]==k]) for k in range(5)]
    probs=grid_probabilities(gram,splits,y,records)
    def objective(p):
        return np.mean([score_grid(y[test],p[test],site[test],task=='adhd')
                        for _,test in splits])
    c=max(h.CS,key=lambda c:objective(probs[c]))
    return c,probs[c],objective(probs[c])


def atlas_external(grams, availability, ref, task, n_test):
    atlases=tuple(grams)
    y,site,fold=(np.asarray(ref[k]) for k in ('y','site','fold'))
    inner=np.full((len(y),len(atlases)),np.nan)
    raw=np.full((n_test,len(atlases)),np.nan)
    head={}
    for i,a in enumerate(atlases):
        available=availability[a]
        test=np.flatnonzero(available[len(y):])
        if test.size:
            train=np.flatnonzero(available[:len(y)])
            inner_log=[]
            c,inner[:,i],_=external_selection(grams[a],y,site,fold,available[:len(y)],task,inner_log)
            head[a]=dict(inner=inner_log,final={})
            raw[test,i]=gram_predict(grams[a],train,test+len(y),y,c,head[a]['final'])
    c,weights=probability_weighting(inner,y,raw,atlases)
    return dict(b=priority(raw,atlases,task),c=c),dict(stack=weights,atlas_h1=head)


def simplex(atlases):
    # Ascending tuple order fixes tie-breaking before looking at any labels.
    return [tuple(x/4 for x in v) for v in product(range(5),repeat=len(atlases)) if sum(v)==4]


def weighted_views(banks, n, weights):
    """Average by region support, with single-view people always using weight 1."""
    result=np.zeros((n,116,1024),dtype=np.float64)
    den=np.zeros((n,116),dtype=np.float64)
    people_weight=np.zeros(n)
    for (ix,_,_),weight in zip(banks.values(),weights,strict=True):
        people_weight[ix]+=weight
    for (ix,x,support),weight in zip(banks.values(),weights,strict=True):
        # For a view subset whose grid weights are all zero, use equal weights.
        w=np.where(people_weight[ix]==0,1.,weight)
        for start in range(0,len(ix),48):
            sl=slice(start,start+48)
            result[ix[sl]]+=x[sl]*w[sl,None,None]
            den[ix[sl]]+=support[sl]*w[sl,None]
    result/=np.where(den>0,den,1.)[:,:,None]
    return result.reshape(n,-1)


def weighted_dev(grams, ref):
    y,site,fold,keys=(np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    out=np.full(len(y),np.nan)
    choices=[]
    for k in range(5):
        train=np.flatnonzero(fold!=k)
        test=np.flatnonzero(fold==k)
        splits=h.inner_partition(train,y,keys)
        candidates=[]
        trials=[]
        for weights,gram in grams.items():
            inner=[]
            probs=grid_probabilities(gram,splits,y,inner)
            trials.append(dict(weights=weights,inner=inner))
            c=max(h.CS,key=lambda c:auc(y[train],probs[c][train],site[train]))
            candidates.append((auc(y[train],probs[c][train],site[train]),weights,c))
        _,weights,c=max(candidates,key=lambda candidate:candidate[0])
        record={}
        out[test]=gram_predict(grams[weights],train,test,y,c,record)
        choices.append(dict(fold=k+1,weights=weights,C=c,final=record,outer=endpoint(y[test],out[test]),
                            trials=trials))
    assert np.isfinite(out).all()
    return out,choices
