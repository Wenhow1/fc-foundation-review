"""Development-only nested linear probes and paired complementarity estimates."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
from itertools import combinations
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import rankdata
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sources import ATLAS, REFERENCE, D, Q, bound, parser, raw_path
from external16.protocol import read, write
from tg0 import reference, tangent

SEED=11
BOOTSTRAP=2000
C_GRID=tuple(10.**e for e in range(-4,5))
FEATURES=('Pearson','Tangent')
PRIVATE=D/'scores-private'


def split(index, y, k):
    cv=StratifiedKFold(n_splits=k,shuffle=True,random_state=SEED)
    return [(index[a],index[b]) for a,b in cv.split(index,y[index])]


def linear(x,y,C):
    return LogisticRegression(C=C,class_weight='balanced',solver='newton-cholesky',
                              max_iter=2000,tol=1e-8).fit(x,y)


def from_gram(a,b):
    center=a.mean(0)
    G=a-center[:,None]-center+center.mean()
    cross=b-center-b.mean(1)[:,None]+center.mean()
    scale=G.trace()/len(a)
    assert scale>0
    eig,u=np.linalg.eigh(G/scale)
    keep=eig>max(1,eig[-1])*1e-12
    root=np.sqrt(eig[keep])
    v=u[:,keep]
    return v*root,cross/scale@v/root


class Features:
    def __init__(self,kind,array):
        self.kind=kind
        self.array=array
        self.gram=array@array.T if kind=='Pearson' else None

    def fit(self,idx,tst):
        assert not np.intersect1d(idx,tst).size
        if self.gram is not None:
            return from_gram(self.gram[np.ix_(idx,idx)],self.gram[np.ix_(tst,idx)])
        inv=reference(self.array[idx])
        a,b=tangent(self.array[idx],inv),tangent(self.array[tst],inv)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        return from_gram(a@a.T,b@a.T)


def eval_record(y,p):
    return dict(n=len(y),auc=roc_auc_score(y,p),loss=log_loss(y,p,labels=[0,1]))


def tune(features,fit_ids,y):
    evidence={c:[] for c in C_GRID}
    for a,b in split(fit_ids,y,5):
        x,z=features.fit(a,b)
        for c in C_GRID:
            lr=linear(x,y[a],c)
            evidence[c].append(dict(train=eval_record(y[a],lr.predict_proba(x)[:,1]),
                                    validation=eval_record(y[b],lr.predict_proba(z)[:,1])))
    c=max(C_GRID,key=lambda k:np.mean([i['validation']['auc'] for i in evidence[k]]))
    return c,evidence


def atlas_fit(tag,mode,kind,records,features,need_inner3):
    y=np.array([r['y'] for r in records])
    fold=np.array([r['fold'] for r in records])
    keys=np.array([r['key'] for r in records])
    seen=set(keys)
    assert len(seen)==len(y) and set(fold)==set(range(5))
    cohort=hashlib.sha256('\n'.join(f'{k}:{l}' for k,l in zip(keys,fold,strict=True)).encode()).hexdigest()
    dest=PRIVATE/ATLAS[tag]/mode/kind
    for i in range(5):
        path=dest/f'fold-{i}.json'
        if path.is_file():
            assert read(path)['cohort']==cohort
            continue
        train=np.flatnonzero(fold!=i);test=np.flatnonzero(fold==i)
        c,log=tune(features,train,y)
        x,z=features.fit(train,test)
        lr=linear(x,y[train],c)
        p=lr.predict_proba(z)[:,1]
        folds=[]
        if need_inner3:
            for a,b in split(train,y,3):
                # No observation from the held part of the three-fold contributes to its C or reference.
                sub_c,tuning=tune(features,a,y)
                u,v=features.fit(a,b)
                head=linear(u,y[a],sub_c)
                predictions=head.predict_proba(v)[:,1]
                folds.append(dict(keys=keys[b].tolist(),y=y[b].tolist(),p=predictions.tolist(),C=sub_c,
                                  tune=tuning,train=eval_record(y[a],head.predict_proba(u)[:,1]),
                                  validation=eval_record(y[b],predictions)))
        write(path,dict(cohort=cohort,keys=keys[test].tolist(),fold=i,y=y[test].tolist(),
                        p=p.tolist(),train=eval_record(y[train],lr.predict_proba(x)[:,1]),
                        test=eval_record(y[test],p),C=c,tune=log,inner3=folds))
        write(dest/'progress.json',dict(done=i+1,total=5))


def selection():
    people,_,_=bound()
    coverage=read(D/'coverage.json')
    assert list(coverage)==sorted(ATLAS) or set(coverage)==set(ATLAS)
    kept=tuple(a for a in ATLAS if coverage[a]['n'])
    assert all(a in kept for a in REFERENCE)
    found={}
    for atlas in kept:
        d=D/'roi-status-private'/ATLAS[atlas]
        found[atlas]=set(row['key'] for row in people if read(d/(row['file']+'.json'))['state']=='ok')
    common=set.intersection(*found.values())
    n_by_fold=Counter(row['fold'] for row in people if row['key'] in common)
    by_class=Counter((row['fold'],row['y']) for row in people if row['key'] in common)
    # Each existing outer fold must have both classes and nested 5-fold fits must be feasible.
    enough=all(by_class[(fold,y)]>0 for fold in range(5) for y in (0,1))
    if enough:
        for fold in range(5):
            for y in (0,1):
                count=sum(n for (f,c),n in by_class.items() if f!=fold and c==y)
                enough &= count >= 8
    write(D/'cohort.json',dict(main_n=len(common),folds=dict(n_by_fold),kept=kept,
                              by_atlas={a:len(f) for a,f in found.items()},main_feasible=bool(enough)))
    return people,kept,found,common if enough else set()


def bind_worker(state):
    global selection_cached
    selection_cached=state


def work(atlas):
    people,_,found,common=selection_cached
    available=[row for row in people if row['key'] in found[atlas]]
    counts=Counter((r['fold'],r['y']) for r in available)
    if not all(counts[(f,y)]>0 and sum(counts[(k,y)] for k in range(5) if k!=f)>=5
               for f in range(5) for y in (0,1)):
        write(PRIVATE/ATLAS[atlas]/'insufficient.json',dict(n=len(available),reason='insufficient fold-by-label coverage'))
        return atlas
    xpearson,xcov=[],[]
    for row in available:
        x,_=parser(raw_path(row,atlas).read_bytes())
        n=x.shape[1]
        xpearson.append(np.corrcoef(x.T)[np.triu_indices(n,1)])
        xcov.append(LedoitWolf().fit(StandardScaler().fit_transform(x)).covariance_)
    masks=np.array([r['key'] in common for r in available])
    shared=masks.all() and len(masks)>0
    for kind,values in zip(FEATURES,(xpearson,xcov),strict=True):
        a=np.asarray(values)
        if common:
            atlas_fit(atlas,'main',kind,[r for r in available if r['key'] in common],
                      Features(kind,a[masks]),True)
        if not shared:
            atlas_fit(atlas,'available',kind,available,Features(kind,a),False)
    return atlas


def metrics(y,fold,p,ix=None):
    values=[]
    if ix is None:
        ix=[np.flatnonzero(fold==k)[None,:] for k in range(5)]
    for ind in ix:
        labels=y[ind];prob=p[ind];pos=labels==1
        n1=pos.sum(1);n0=ind.shape[1]-n1
        rank=rankdata(prob,axis=1)
        auc=((rank*pos).sum(1)-n1*(n1+1)/2)/(n1*n0)
        correct=(prob>=.5)==labels
        sen=(correct&pos).sum(1)/n1
        spe=(correct&~pos).sum(1)/n0
        values.append(np.stack((auc,correct.mean(1),(sen+spe)*.5,sen,spe),axis=1))
    return np.mean(values,axis=0)


def indices(y,fold):
    rng=np.random.default_rng(SEED)
    out=[]
    for k in range(5):
        a=np.flatnonzero((fold==k)&(y==0))
        b=np.flatnonzero((fold==k)&(y==1))
        assert min(len(a),len(b))>0
        draws_a=rng.choice(a,(BOOTSTRAP,len(a)))
        draws_b=rng.choice(b,(BOOTSTRAP,len(b)))
        out.append(np.vstack((np.r_[a,b],np.c_[draws_a,draws_b])))
    return out


def stats(y,fold,bank,ref):
    sample=indices(y,fold)
    vals={tag:metrics(y,fold,p,sample) for tag,p in bank.items()}
    labels=('auc','acc','balanced_acc','sensitivity','specificity')
    r={}
    for tag,a in vals.items():
        diff=a-vals[ref]
        r[tag]=dict(metrics=dict(zip(labels,a[0])),ci95=dict(zip(labels,np.quantile(a[1:],[.025,.975],axis=0).T.tolist())),
                    delta=dict(zip(labels,diff[0])),delta_ci95=dict(zip(labels,np.quantile(diff[1:],[.025,.975],axis=0).T.tolist())))
    return r


def summary_for(kept,kind):
    keys=[];labels=[];folds=[];scores={a:[] for a in kept}
    for readout in ('BestSingleInner3','ProbabilityMean','Stack','AAL116_CC200_Mean'):
        scores[readout]=[]
    choices=[]
    meta_logs=[]
    for fold in range(5):
        rows={a:read(PRIVATE/ATLAS[a]/'main'/kind/f'fold-{fold}.json') for a in kept}
        anchor=rows[kept[0]]
        assert all(v['keys']==anchor['keys'] and v['y']==anchor['y'] for v in rows.values())
        keys.extend(anchor['keys']);labels.extend(anchor['y']);folds.extend([fold]*len(anchor['keys']))
        X=np.column_stack([row['p'] for row in rows.values()])
        for a,v in rows.items():
            scores[a].extend(v['p'])
        oof={}
        oof_y=[y for r in anchor['inner3'] for y in r['y']]
        pool_key=[k for r in anchor['inner3'] for k in r['keys']]
        assert len(set(pool_key))==len(pool_key) and not set(pool_key)&set(anchor['keys'])
        for a,row in rows.items():
            assert [k for r in row['inner3'] for k in r['keys']]==pool_key
            assert [y for r in row['inner3'] for y in r['y']]==oof_y
            oof[a]=[p for r in row['inner3'] for p in r['p']]
        best=max(kept,key=lambda a:np.mean([r['validation']['auc'] for r in rows[a]['inner3']]))
        choices.append(best)
        train_x=np.column_stack(list(oof.values()))
        stack=linear(train_x,np.array(oof_y),1.)
        pred_stack=stack.predict_proba(X)[:,1]
        scores['Stack'].extend(pred_stack)
        scores['ProbabilityMean'].extend(X.mean(1))
        scores['AAL116_CC200_Mean'].extend(np.mean([rows[a]['p'] for a in REFERENCE],axis=0))
        scores['BestSingleInner3'].extend(rows[best]['p'])
        meta_logs.append(dict(fold=fold,stack_C=1.,train=eval_record(oof_y,stack.predict_proba(train_x)[:,1]),
                              validation=eval_record(anchor['y'],pred_stack),estimator_coefficients=stack.coef_.tolist()))
    assert len(set(keys))==len(keys)
    y,fold=np.array(labels),np.array(folds)
    bank={a:np.array(p) for a,p in scores.items()}
    summary=stats(y,fold,bank,'BestSingleInner3')
    errors={a:(bank[a]>=.5)!=y for a in kept}
    wrong_counts=np.sum([errors[a] for a in kept],axis=0)
    two=errors[REFERENCE[0]].astype(int)+errors[REFERENCE[1]]
    partial=int(((wrong_counts>0)&(wrong_counts<len(kept))).sum())
    partial2=int((two==1).sum())
    change=(partial-partial2)/len(y)
    condition_a=change>=.10
    winners=[k for k in ('ProbabilityMean','Stack')
             if summary[k]['delta']['auc']>=.01 and summary[k]['delta_ci95']['auc'][0]>0]
    pairs={}
    for a,b in combinations(kept,2):
        v1=cohen_kappa_score(errors[a],errors[b])
        v2=np.corrcoef(bank[a],bank[b])[0,1]
        pairs[a+' / '+b]=dict(kappa=float(v1) if np.isfinite(v1) else None,
                              score_r=float(v2) if np.isfinite(v2) else None)
    aggregate=dict(n=len(y),atlas=list(kept),scores=summary,choices=choices,
                   highest_observed_single=max(kept,key=lambda a:summary[a]['metrics']['auc']),
                   wrong_counts=np.bincount(wrong_counts,minlength=len(kept)+1).tolist(),partial=partial,
                   two_wrong_counts=np.bincount(two,minlength=3).tolist(),two_partial=partial2,
                   pairwise=pairs,partial_delta_pp=100*change,condition_a=condition_a,
                   condition_b=bool(winners),qualifying_combinations=winners,pass_both=bool(condition_a and winners))
    write(PRIVATE/(kind+'-combined.private.json'),dict(keys=keys,y=labels,fold=folds,p=scores,
                                                      stack=meta_logs,best_single_inner3=choices))
    write(D/(kind+'.json'),aggregate)
    return aggregate


def available_scores(kept,common,found):
    banks={}
    for atlas in kept:
        warn=PRIVATE/ATLAS[atlas]/'insufficient.json'
        if warn.is_file():
            banks[atlas]={'unavailable':read(warn)}
            continue
        mode='main' if common==found[atlas] else 'available'
        banks[atlas]={}
        for kind in FEATURES:
            source=PRIVATE/ATLAS[atlas]/mode/kind
            all_folds=[read(source/f'fold-{i}.json') for i in range(5)]
            y=np.concatenate([r['y'] for r in all_folds]);fold=np.concatenate([np.full(len(r['y']),i) for i,r in enumerate(all_folds)])
            p=np.concatenate([r['p'] for r in all_folds])
            banks[atlas][kind]=dict(n=len(y),**stats(y,fold,{atlas:p},atlas)[atlas])
    return banks


def main():
    global selection_cached
    os.umask(0o077)
    assert read(D/'provenance.json')['passed'] and read(D/'progress.json')['phase'] in ('prepared','scoring','complete')
    with (D/'score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        selection_cached=selection()
        _,kept,found,common=selection_cached
        assert len(kept)>=2
        write(D/'progress.json',dict(phase='scoring',atlases=list(kept),main_n=len(common),updated=time.time()))
        with ProcessPoolExecutor(max_workers=5,initializer=bind_worker,initargs=(selection_cached,)) as pool:
            for k in pool.map(work,kept):
                print('atlas endpoints complete',k,flush=True)
        summary={k:summary_for(kept,k) for k in FEATURES} if common else {}
        complementary=bool(summary and any(v['pass_both'] for v in summary.values()))
        write(D/'aggregate.json',dict(main=summary,available=available_scores(kept,common,found),
              historical=dict(n=718,both_wrong=150,partial=164),supports_more_atlases=complementary,
              fit_modes=['Pearson','Tangent'],frozen_C_grid=C_GRID,stack_C=1.,
              development=read(D/'cohort.json'),coverage=read(D/'coverage.json'),completed=time.time()))
        write(D/'progress.json',dict(phase='complete',atlases=list(kept),main_n=len(common),updated=time.time()))


if __name__=='__main__':
    main()
