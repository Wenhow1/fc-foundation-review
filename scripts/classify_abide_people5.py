"""Paired five-fold ABIDE probes with one frozen vector per available atlas."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def metrics(y,p,threshold):
    auc=roc_auc_score(y,p)
    ba=balanced_accuracy_score(y,p>=threshold)
    return np.array([auc,ba])


def fold_metrics(probs,y,fold,threshold):
    return np.array([[metrics(y[fold==k],p[fold==k],threshold) for k in range(5)] for p in probs])


def summarize(values):
    return dict(zip(('AUROC','balanced_accuracy'),values.tolist()))


def fit(x,y,fold,c):
    result=np.empty((len(x),len(y)))
    for k in range(5):
        tr,te=fold!=k,fold==k
        assert set(np.unique(y[tr]))=={0,1} and set(np.unique(y[te]))=={0,1}
        for j,seed_x in enumerate(x):
            classifier=make_pipeline(StandardScaler(),LogisticRegression(C=c,solver='lbfgs',max_iter=1500,tol=1e-8))
            classifier.fit(seed_x[tr],y[tr])
            result[j,te]=classifier.predict_proba(seed_x[te])[:,1]
    return result


def load_features(run,split,cfg,split_hash):
    present=np.array([[a in r['views'] for a in cfg['atlas_priority']] for r in split])
    features=np.zeros((len(cfg['seeds']),len(split),len(cfg['atlas_priority']),32))
    loaded=np.zeros_like(present)
    for part in range(4):
        with np.load(run/f'embeddings_{part}.private.npz') as data:
            assert str(data['split_hash'])==split_hash
            for (person,atlas),v in zip(data['addresses'],data['vectors'],strict=True):
                assert not loaded[person,atlas]
                loaded[person,atlas]=True
                features[:,person,atlas]=v
    np.testing.assert_array_equal(present,loaded)
    n=present.sum(axis=1)
    avg=features.sum(axis=2)/n[None,:,None]
    lengths=np.linalg.norm(avg,axis=-1,keepdims=True)
    assert np.min(lengths)>1e-10
    fused=avg/lengths
    single=features[:,np.arange(len(n)),present.argmax(axis=1)]
    np.testing.assert_allclose(single[:,n==1],fused[:,n==1],atol=1e-6)
    return present,features,fused,single


def bootstrap_auc(p,y,w):
    order=np.argsort(p)
    sorted_p=p[order]
    start=np.r_[0,np.flatnonzero(np.diff(sorted_p))+1]
    pos=np.add.reduceat(w[:,order]*y[order],start,axis=1)
    neg=np.add.reduceat(w[:,order]*(1-y[order]),start,axis=1)
    return (pos*(np.cumsum(neg,axis=1)-neg/2)).sum(axis=1)/(pos.sum(axis=1)*neg.sum(axis=1))


def paired_interval(y,fold,left,right,cfg):
    rng=np.random.default_rng(cfg['bootstrap_seed'])
    draws=cfg['bootstrap_draws']
    deltas=np.zeros(draws)
    for k in range(5):
        te=fold==k
        labels=y[te]
        weights=np.zeros((draws,len(labels)),dtype=int)
        for group in (0,1):
            loc=np.flatnonzero(labels==group)
            weights[:,loc]=rng.multinomial(len(loc),np.full(len(loc),1/len(loc)),size=draws)
        for a,b in zip(left,right,strict=True):
            deltas+=(bootstrap_auc(a[te],labels,weights)-bootstrap_auc(b[te],labels,weights))/(5*len(left))
    return np.quantile(deltas,[0.025,0.975]).tolist()


def run_probe(run,verify):
    cfg=json.loads((run/'abide_people5.json').read_text())
    freeze=json.loads((run/'freeze.json').read_text())
    split_path=run/'folds.private.json'
    assert hashlib.sha256(split_path.read_bytes()).hexdigest()==freeze['split_sha256']
    split=json.loads(split_path.read_text())
    y=np.array([p['y'] for p in split])
    fold=np.array([p['fold'] for p in split])
    avail,features,fused,single=load_features(run,split,cfg,freeze['split_sha256'])
    n=avail.sum(axis=1)
    atlas=cfg['atlas_priority']
    oof={}
    cases={}

    def compare(name,keep,inputs,target=y):
        out={}
        scores={}
        for arm,x in inputs.items():
            prob=fit(x[:,keep],target[keep],fold[keep],cfg['classifier_C'])
            oof[name+'_'+arm]=prob
            scores[arm]=fold_metrics(prob,target[keep],fold[keep],cfg['threshold'])
            out[arm]={'mean':summarize(scores[arm].mean(axis=(0,1))),
                      'by_fold':scores[arm].mean(axis=0).tolist(),
                      'by_seed':scores[arm].mean(axis=1).tolist()}
        delta={}
        for arm,score in scores.items():
            if arm!='fused':
                diff=scores['fused']-score
                delta[arm]={'mean':summarize(diff.mean(axis=(0,1))),'by_fold':diff.mean(axis=0).tolist()}
        cases[name]={'people':int(keep.sum()),'ASD':int(target[keep].sum()),'arms':out,'fused_minus':delta}

    all_people=np.ones(len(y),dtype=bool)
    compare('all',all_people,{'single':single,'fused':fused,'availability':avail[None].astype(float)})
    main=cases['all']
    main['fused_minus']['single']['paired_AUROC_interval']=paired_interval(y,fold,oof['all_fused'],oof['all_single'],cfg)
    for j,aid in enumerate(atlas):
        compare('has_'+aid,avail[:,j],{'single':features[:,:,j],'fused':fused})
    compare('all_five',n==5,{'fused':fused,**{a:features[:,:,j] for j,a in enumerate(atlas)}})
    groups={}
    for size in range(1,6):
        keep=n==size
        groups[str(size)]={'people':int(keep.sum()),'ASD':int(y[keep].sum())}
        # Pooled OOF for descriptive groups: both classifiers trained on the original full training folds.
        for arm in ('single','fused'):
            groups[str(size)][arm]=summarize(np.mean([metrics(y[keep],p[keep],cfg['threshold']) for p in oof['all_'+arm]],axis=0))
    multiple=n>=2
    groups['two_or_more']={'people':int(multiple.sum()),'ASD':int(y[multiple].sum())}
    for arm in ('single','fused'):
        groups['two_or_more'][arm]=summarize(np.mean([
            metrics(y[multiple],p[multiple],cfg['threshold']) for p in oof['all_'+arm]
        ],axis=0))
    shuffled=y.copy()
    rng=np.random.default_rng(cfg['bootstrap_seed'])
    for k in range(5):
        shuffled[fold==k]=rng.permutation(y[fold==k])
    compare('permuted',all_people,{'single':single,'fused':fused},shuffled)
    out={'freeze':freeze,'config':cfg,'nviews':int(n.sum()),'first_view_counts':dict(Counter(p['views'][0] for p in split)),
         'fold_ASD_control':[[int(y[fold==k].sum()),int((1-y[fold==k]).sum())] for k in range(5)],
         'cases':cases,'n_views_subgroups_pooled_OOF':groups}
    results=run/'abide_people5.json.results'
    predictions=run/'probes.private.npz'
    if verify:
        with np.load(predictions) as previous:
            assert set(previous.files)==set(oof)
            for key,v in oof.items():
                np.testing.assert_array_equal(previous[key],v)
        assert json.loads(results.read_text())==out
        print('Independent refit reproduced all OOF predictions and metrics.')
    else:
        np.savez(predictions,**oof)
        results.write_text(json.dumps(out,indent=2,allow_nan=False))
    print(main['fused_minus']['single'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    run_probe(args.run,args.verify)
