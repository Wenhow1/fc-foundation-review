"""CPU-only audit of the public AAL116 H1/H2 and alternative development readouts."""
from functools import lru_cache
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

import numpy as np
from sklearn.linear_model import LogisticRegression
from common116 import atlas_fc, cohorts, f, mapping, native_lr, paired_draws, task_metrics, torch
from external16.protocol import digest,read,write
from external16.run import from_gram
from frozen_checkpoint import bind
from head1207_common import ROOT as HEAD, SOURCE, inputs
from head1207_fit import h,project
from native import auc
from task22.registry import MODEL,OUT

TASKS = ('asd','adhd','ucla')
MAP_228 = Q.parent/'arch25/task5/228'
MAP_SHA = '8543f484c2e58e7e6de491a5d4880d171ff9a6618719156cd054e3a555559d71'
FRACTIONS = (.25,.5,.75,1.)
METHODS = ('PCA64','228','max','mean')


def phase(stage,**detail):
    write(OUT/'heads-progress.json',dict(stage=stage,**detail))


def loaders(task):
    private,roster,ref,_ = inputs(task)
    banks = {a:np.load(SOURCE/f'dev-{task}-{a}.npy',mmap_mode='r',allow_pickle=False)
             for a in roster['atlas_order']}
    return private,roster,ref,banks


def overfit_rows(task,private,roster):
    h1=read(private/'H1.private.json')['fit']
    rows = []
    for atlas in roster['atlas_order']:
        for k in range(5):
            logs = [r for r in h1[atlas] if r['fold']==k]
            final, = (r for r in logs if r['split']==3)
            c=final['C']
            edge = '下界' if c==min(h.CS) else '上界' if c==max(h.CS) else '内部'
            for r in logs:
                if r['C']==c:
                    rows.append(dict(task=task,atlas=atlas,head='H1',fold=k+1,split=r['split']+1,
                                     train=r['train'],eval=r['eval'],C=c,grid=edge))
            folder = HEAD/'H2-fits'/task/atlas/f'fold{k}'
            final = read(folder/'fold.private.json')
            result = dict(task=task,atlas=atlas,head='H2',fold=k+1,dropout=final['dropout'])
            for split in range(3):
                entry = folder/f'inner{split}'/f"p{final['dropout']:g}"
                curve = read(entry/'curve.json')
                best = read(entry/'done.private.json')['best_epoch']
                r = curve[best-1]
                rows.append(dict(result,split=split+1,train=r['train'],eval=r['validation'],
                                 best=best,stopped=curve[-1]['epoch']))
            curve = read(folder/'refit/curve.json')
            rows.append(dict(result,split=4,train=curve[-1]['train'],eval=final['outer_evaluation'],
                             best=final['epochs'],stopped=curve[-1]['epoch']))
    return rows


def transformed(K,a,b):
    return from_gram(K[np.ix_(a,a)],K[np.ix_(b,a)])


def fit_endpoint(y,x,z,c):
    model = LogisticRegression(C=c,class_weight='balanced',solver='newton-cholesky',
                               max_iter=2000,tol=1e-8).fit(x,y)
    return model.predict_proba(z)[:,1]


def nested(train,test,keys,y,site,available,features):
    grid = {c:np.full(len(y),np.nan) for c in h.CS}
    for a,b in h.inner_partition(train,y,keys):
        a,b = a[available[a]],b[available[b]]
        x,z = features(a,b)
        for c in h.CS:
            grid[c][b] = fit_endpoint(y[a],x,z,c)
    a,b = train[available[train]],test[available[test]]
    best = max(h.CS,key=lambda c:auc(y[a],grid[c][a],site[a]))
    x,z = features(a,b)
    return b,fit_endpoint(y[a],x,z,best),best


def probability(ref,roster,folds,matrices,frac=1.,rep=0,pca=False):
    keys,y,site,fold = (np.asarray(ref[k]) for k in ('keys','y','site','fold'))
    p = np.full(len(y),np.nan)
    chosen = []
    for k in folds:
        test = np.flatnonzero(fold==k)
        train = np.flatnonzero(fold!=k)
        if frac!=1.:
            rng = np.random.default_rng(1100+k*5+rep)
            train = np.sort(np.concatenate([rng.choice(train[y[train]==label],
                                         int(np.floor((y[train]==label).sum()*frac)),replace=False)
                                            for label in (0,1)]))
        for atlas in roster['atlas_order']:
            ix = np.asarray(roster['views'][atlas])
            available=np.isin(np.arange(len(y)),ix)
            def features(a,b):
                if pca:
                    with np.errstate(invalid='ignore'):
                        dense,train_index,valid_index = project(
                            matrices[atlas],np.searchsorted(ix,a),np.searchsorted(ix,b))
                    x,z = dense[train_index].astype(float),dense[valid_index].astype(float)
                    return from_gram(x@x.T,z@x.T)
                return transformed(matrices[atlas],a,b)
            ids,pr,c = nested(train,test,keys,y,site,available,features)
            take = ~np.isfinite(p[ids])
            p[ids[take]] = pr[take]
            chosen.append(dict(fold=k+1,atlas=atlas,C=c))
    assert np.isfinite(p).all()
    return p,chosen


def kernels(roster,banks,method):
    out = {}
    n = len(roster['y'])
    for atlas,x in banks.items():
        ix = np.asarray(roster['views'][atlas])
        if method in ('max','mean'):
            supports = [mapping(roster['keys'][i].split('/')[0]+'/'+atlas)[1] for i in ix]
            if method=='max':
                x = np.where(np.asarray(supports)[:,:,None],x,-np.inf).max(1)
            else:
                x = x.sum(1)/np.asarray(supports).sum(1)[:,None]
        x = x.reshape(len(ix),-1).astype(np.float64,copy=False)
        assert np.isfinite(x).all()
        gram = np.zeros((n,n))
        gram[np.ix_(ix,ix)] = x@x.T
        out[atlas] = gram
    return out


def learn(task,roster,ref,banks):
    mat = kernels(roster,banks,'flatten')
    out = []
    for frac in FRACTIONS:
        for rep in range(5):
            phase('learning-curve',task=task,fraction=frac,replicate=rep+1)
            p,settings = probability(ref,roster,range(5),mat,frac,rep)
            ref_y,site,fold = (np.asarray(ref[k]) for k in ('y','site','fold'))
            au = [auc(ref_y[fold==k],p[fold==k],site[fold==k]) for k in range(5)]
            out.append(dict(task=task,fraction=frac,replicate=rep+1,auc=au,C=settings))
            if frac==1.:
                np.testing.assert_allclose(p,ref['p'],atol=1e-8,rtol=0)
            write(OUT/f'{task}-learning.json',out)


@lru_cache(None)
def weights228(cell):
    registry = MAP_228/'index.json'
    assert digest(registry)==MAP_SHA
    entry, = [r for r in read(registry).values() if r['file']==cell+'.npy']
    file = MAP_228/entry['file']
    assert digest(file)==entry['sha256']
    w = np.load(file,allow_pickle=False).astype(np.float64)
    assert w.shape[1]==228 and (w>=0).all()
    return (w/np.maximum(w.sum(0),np.finfo(w.dtype).tiny)).T


@torch.inference_mode()
def regional228(task,roster,model,build,sha):
    dev,_,index,_ = cohorts()
    rows = {r['key']:r for r in dev[task]}
    banks = {}
    for a in roster['atlas_order']:
        ix = roster['views'][a]
        path = D/'private'/f'{task}-{a}-228.npy'
        stamp = path.with_suffix('.json')
        binding = dict(sha=sha,map_sha=MAP_SHA,keys=[roster['keys'][i] for i in ix])
        if not (path.is_file() and stamp.is_file()):
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix('.partial')
            b = np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float64,shape=(len(ix),228,1024))
            seen = set()
            for j,i in enumerate(ix):
                key = roster['keys'][i]
                w = weights228(key.split('/')[0]+'__'+a)
                cell,fc,coord = atlas_fc(rows[key],a,index,seen,None)
                g = build(cell,fc,coord,torch.zeros_like(fc,dtype=torch.bool),None,False)
                b[j] = w@model.encode([g])[0].numpy()
                if j%100==0:
                    phase('encoding-228',task=task,atlas=a,done=j,total=len(ix))
            b.flush()
            del b
            tmp.replace(path)
            write(stamp,binding)
        assert read(stamp)==binding
        banks[a] = np.load(path,mmap_mode='r',allow_pickle=False)
    return banks


def readout(task,roster,ref,banks,model,build,sha,method):
    path = OUT/f'{task}-{method}.json'
    if path.is_file():
        return
    phase('fitting-readout',task=task,method=method)
    if method=='228':
        banks = regional228(task,roster,model,build,sha)
    p,cs = probability(ref,roster,range(5),banks if method=='PCA64' else kernels(roster,banks,method),
                       pca=method=='PCA64')
    r = dict({k:ref[k] for k in ('keys','y','site','fold')},p=p.tolist())
    write(D/'private'/f'{task}-{method}.private.json',dict(r,C=cs,checkpoint=sha))
    score = task_metrics(r,p)
    write(path,dict(task=task,method=method,n=len(p),metrics=score.tolist(),
                    delta=(score-task_metrics(ref,ref['p'])).tolist(),
                    ci=np.quantile(paired_draws(r,ref),(.025,.975),axis=0).T.tolist()))


if __name__=='__main__':
    os.umask(0o077)
    mode = sys.argv[1]
    if mode=='overfit':
        for task in TASKS:
            private,roster,ref,banks = loaders(task)
            write(OUT/f'{task}-overfit.json',overfit_rows(task,private,roster))
            learn(task,roster,ref,banks)
        phase('overfit-complete')
    else:
        assert mode=='readouts'
        model,build,_,path,_ = bind(MODEL)
        for task in TASKS:
            _,roster,ref,banks = loaders(task)
            for method in METHODS:
                readout(task,roster,ref,banks,model,build,digest(path),method)
        phase('complete')
