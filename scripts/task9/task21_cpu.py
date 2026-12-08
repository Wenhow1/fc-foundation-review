"""Task 21 H3, alternative LR readouts and fold-local regional explanations."""
from collections import Counter
from itertools import combinations
import fcntl
import os
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from head1207_features import BASE, D, ROOT as HEAD, TAG, TASKS, f, h, legacy
from head1207_fit import fit, export_curves
from native import fit as native_lr
from seed12_metrics import paired_metrics, task_metrics

ROOT = D/'task21'
KS = (16,32)


class TopK(nn.Module):
    """The 12-02 shared scorer and weighted 32-dimensional hidden pool."""
    def __init__(self,k):
        super().__init__()
        self.k=k
        self.hidden=nn.Sequential(nn.Linear(1024,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,32),nn.ReLU())
        self.score=nn.Linear(32,1)
        self.readout=nn.Linear(32,1)

    def forward(self,x):
        x=self.hidden(x.reshape(len(x),-1,1024))
        scores, ids=self.score(x).squeeze(-1).topk(self.k,dim=1)
        rows=x.gather(1,ids[:,:,None].expand(-1,-1,32))
        return self.readout((scores.softmax(1)[:,:,None]*rows).sum(1))


def status(lane, state, **kwargs):
    h.write(ROOT/(lane+'-status.json'),dict(state=state,time=time.time(),**kwargs))


def inputs_for(task):
    folder=HEAD/'private'/task
    ready=folder/'ready.json'
    while not ready.exists():
        proc=Path('/proc')/str(int((HEAD/'features.pid').read_text()))/'cmdline'
        if not proc.is_file() or b'head1207_features.py' not in proc.read_bytes():
            if not ready.exists():
                raise RuntimeError('Frozen feature export exited')
        time.sleep(10)
    roster=h.read(ready)
    ref_path=D/'eval'/TAG/(task+'.private.json')
    assert f.digest(ref_path)==roster['prediction_sha']
    return folder,roster,h.read(ref_path)


def comparison(p,ref):
    a,b=task_metrics(ref,p),task_metrics(ref,ref['p'])
    return dict(n=len(p),metrics=a.tolist(),reference=b.tolist(),delta=(a-b)[:2].tolist(),
                ci95=paired_metrics({**ref,'p':p},ref)[:2])


def topk(task,folder,roster,ref,*,output_root=ROOT,report=status,checkpoints=False):
    n=len(ref['keys'])
    oof=np.full(n,np.nan)
    folds,labels,keys,sites=(np.asarray(ref[k]) for k in ('fold','y','keys','site'))
    fits=output_root/'H3-fits'
    choices=[]
    for atlas in roster['atlas_order']:
        indices=np.asarray(roster['views'][atlas])
        available=np.isin(np.arange(n),indices)
        rank=np.searchsorted(indices,np.arange(n))
        bank=np.load(folder/(atlas+'.npy'),mmap_mode='r',allow_pickle=False)
        x=bank.reshape(len(bank),-1)
        y,site=labels[indices],sites[indices]
        for fold in range(5):
            dest=fits/task/atlas/f'fold{fold}'
            receipt=dest/'fold.private.json'
            train,test=(np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold))
            if receipt.is_file():
                saved=h.read(receipt)
            else:
                results={k:[] for k in KS}
                for inner,(a,b) in enumerate(h.inner_partition(train,labels,keys)):
                    a,b=(rank[ix[available[ix]]] for ix in (a,b))
                    for k in KS:
                        report('H3','fitting',task=task,atlas=atlas,fold=fold+1,inner=inner+1,k=k)
                        results[k].append(fit(x,y,site,a,b,k,11+10*fold+inner,
                                              dest/f'inner{inner}'/f'p{k}',factory=TopK,
                                              checkpoints=checkpoints))
                k=min(KS,key=lambda k:np.mean([r['val_loss'] for r in results[k]]))
                epochs=int(median(r['best_epoch'] for r in results[k]))
                a,b=(rank[ix[available[ix]]] for ix in (train,test))
                report('H3','refitting',task=task,atlas=atlas,fold=fold+1,k=k,epochs=epochs)
                r=fit(x,y,site,a,b,k,11+10*fold+3,dest/'refit',epochs=epochs,inner=False,
                      factory=TopK,checkpoints=checkpoints)
                saved=dict(dropout=k,epochs=epochs,indices=indices[b].tolist(),p=r['predictions'])
                h.write(receipt,saved)
            ix=np.asarray(saved['indices'])
            use=~np.isfinite(oof[ix])
            oof[ix[use]]=np.asarray(saved['p'])[use]
            choices.append(saved['dropout'])
    assert np.isfinite(oof).all()
    h.write(output_root/'private'/f'{task}-H3.private.json',
            {k:v for k,v in {**ref,'p':oof.tolist()}.items() if k in ('keys','y','site','fold','p')})
    count=export_curves(task,roster['atlas_order'],ref,fits_root=fits,output='topk',hyper=KS,
                        output_root=output_root)
    return dict(**comparison(oof,ref),k={str(k):Counter(choices)[k] for k in KS},curve_rows=count)


def alternatives(task,folder,roster,ref):
    y,fold,keys,site=(np.asarray(ref[k]) for k in ('y','fold','keys','site'))
    result={}
    for mode in ('aal116','mean'):
        p=np.full(len(y),np.nan)
        for atlas in roster['atlas_order']:
            status('C2','fitting',task=task,atlas=atlas,readout=mode)
            ix=np.asarray(roster['views'][atlas])
            bank=np.load(folder/(atlas+'.npy'),mmap_mode='r',allow_pickle=False)
            if mode=='mean':
                x=bank.mean(1,dtype=np.float64)
            else:
                dataset=keys[ix[0]].split('/')[0]
                assert all(k.startswith(dataset+'/') for k in keys[ix])
                w=np.load(f.MAP_DIR/(dataset+'__'+atlas+'.npy'),allow_pickle=False).astype(np.float64)
                assert w.shape==(bank.shape[1],116) and (w>=0).all()
                w/=np.maximum(w.sum(0),np.finfo(w.dtype).tiny)
                x=(w.T@bank).reshape(len(bank),-1)
            k=np.zeros((len(y),len(y)))
            k[np.ix_(ix,ix)]=x@x.T
            prediction,_,logs=native_lr(k,y,site,fold,keys,keys,np.isin(np.arange(len(y)),ix))
            available=~np.isfinite(p)&np.isfinite(prediction)
            p[available]=prediction[available]
            h.write(ROOT/'private'/f'{task}-{mode}-{atlas}-endpoints.json',logs)
        assert np.isfinite(p).all()
        h.write(ROOT/'private'/f'{task}-{mode}.private.json',
                {k:v for k,v in {**ref,'p':p.tolist()}.items() if k in ('keys','y','site','fold','p')})
        result[mode]=comparison(p,ref)
    return result


def regions(task,folder,roster,ref):
    status('C3','fitting',task=task)
    atlas=roster['atlas_order'][0]
    bank=np.load(folder/(atlas+'.npy'),mmap_mode='r',allow_pickle=False)
    x=bank.reshape(len(bank),-1).astype(np.float64)
    ix=np.asarray(roster['views'][atlas])
    y,fold,p=(np.asarray(ref[k])[ix] for k in ('y','fold','p'))
    contribution,gradient,top=[],[],[]
    for k in range(5):
        tr,te=fold!=k,fold==k
        mu=x[tr].mean(0)
        left=x[tr]-mu
        gram=left@left.T
        scale=np.trace(gram)/len(left)
        eig,u=np.linalg.eigh(gram/scale)
        keep=eig>max(1,eig[-1])*1e-12
        roots=np.sqrt(eig[keep])
        u=u[:,keep]
        c=next(row['C'] for row in ref['history'][atlas] if row['fold']==k and row['split']==3)
        lr=LogisticRegression(class_weight='balanced',solver='newton-cholesky',C=c,max_iter=2000,tol=1e-8)
        lr.fit(u*roots,y[tr])
        weights=left.T@(u@(lr.coef_[0]/roots))/scale
        observed=x[te]-mu
        np.testing.assert_allclose(expit(observed@weights+lr.intercept_[0]),p[te],rtol=0,atol=1e-6)
        person=(observed*weights).reshape(te.sum(),bank.shape[1],1024).sum(2)
        score=np.abs(person).mean(0)
        contribution.append(score)
        gradient.append(np.linalg.norm(weights.reshape(bank.shape[1],1024),axis=1))
        top.append(np.argsort(-score,kind='stable')[:10]+1)
        np.save(ROOT/'private'/f'{task}-fold{k+1}-region-contribution.private.npy',person)
    jaccard=[len(set(a)&set(b))/len(set(a)|set(b)) for a,b in combinations(top,2)]
    src,_=f.approved_rows(BASE/'development',task)
    key=ref['keys'][ix[0]]
    scan=next(r for r in src if r['dataset']+'/'+r['id']==key)
    _,_,xyz=next(iter(legacy.e.w.views(dict(scan,atlases=[atlas]),legacy.e.DATA,set())))
    values=[np.mean(v,axis=0) for v in (contribution,gradient)]
    xyz=(xyz*100).numpy()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    for ax,value,label in zip(axes,values,('Mean absolute logit contribution','Logit gradient L2 norm')):
        dots=ax.scatter(xyz[:,0],xyz[:,1],c=value,cmap='viridis',s=19)
        ax.set(aspect='equal',xlabel='MNI x (mm)',ylabel='MNI y (mm)',title=label)
        fig.colorbar(dots,ax=ax,shrink=.65)
    fig.suptitle(f'{task.upper()} · {atlas} · C3ns-s11-half')
    fig.savefig(ROOT/f'C3-{task}.png',dpi=145)
    plt.close(fig)
    return dict(n=len(ix),atlas=atlas,top10=(np.argsort(-values[0],kind='stable')[:10]+1).tolist(),
                gradient_top10=(np.argsort(-values[1],kind='stable')[:10]+1).tolist(),
                fold_top10=np.stack(top).tolist(),jaccard=jaccard,mean_jaccard=float(np.mean(jaccard)),
                mean_abs_contribution=values[0].tolist(),gradient_norm=values[1].tolist())


def main(lane):
    run={'H3':topk,'C2':alternatives,'C3':regions}[lane]
    order=TASKS if lane!='C3' else ('asd','ucla','adhd')
    os.umask(0o077)
    (ROOT/'private').mkdir(parents=True,exist_ok=True)
    threads=3 if lane=='H3' else 1
    torch.set_num_threads(threads)
    with (ROOT/(lane+'.lock')).open('a') as lock,threadpool_limits(limits=threads):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            status(lane,'waiting_features')
            for t in order:
                path=ROOT/f'{lane}-{t}.json'
                if not path.is_file():
                    h.write(path,run(t,*inputs_for(t)))
            status(lane,'complete')
        except Exception as exc:
            status(lane,'failed',error=type(exc).__name__)
            raise


if __name__=='__main__':
    main(sys.argv[1])
