"""Shared ROI PCA using additive person-wise raw-node moments and nested R4 splits."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh
from sklearn.metrics import roc_auc_score, roc_curve, log_loss
from sklearn.model_selection import StratifiedKFold
from fit import ROOT,CACHE,ARM,CS,SIZES,boundary
from fit import r
from sklearn.linear_model import LogisticRegression

DS=(8,16,32,64,128)
WIDTH=1024
TRI=np.tril_indices(WIDTH)


@torch.inference_mode()
def moments(task,rows,atlases,flat,slots):
    src=CACHE/'node-moments'/task
    src.mkdir(exist_ok=True,parents=True)
    ck=torch.load(r.b/ARM/'train/epoch_020.pt',weights_only=False,map_location='cpu')
    model=r.design.Design(ck['config'])
    r.s.configure_encoder(model.encoder,qk_norm=True)
    model.load_state_dict(ck['model']);model.encoder.decoder=r.SelfPairReadout();model.eval()
    assert ck['step']==82260
    info=json.loads((CACHE/(task+'.json')).read_text())
    assert info['checkpoint']==r.s.e.sha(r.b/ARM/'train/epoch_020.pt') and info['atlases']==atlases
    for i,row in enumerate(rows):
        path=src/f'{i}.npy'
        if path.exists():continue
        obs=[]
        for j,(atlas,(fc,xyz,cell)) in enumerate(r.study.views(row,atlases).items()):
            assert atlas==atlases[j]
            if j==0:
                h=np.asarray(flat[i]).reshape(-1,WIDTH)
            else:
                g=r.design.graph(ck['config'],cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
                h=model(g,torch.arange(len(fc)).expand(2,-1)).reshape(len(fc),WIDTH).numpy()
            assert h.shape==(len(fc),WIDTH)
            w,empty=r.matrix(cell)
            pooled=slots[j*len(rows)+i]
            np.testing.assert_array_equal(empty.numpy(),pooled[-45:])
            np.testing.assert_allclose(w.numpy()@h,pooled[:-45].reshape(45,WIDTH),atol=3e-5,rtol=3e-5)
            obs.append(h)
        h=np.concatenate(obs).astype(float)
        raw=np.concatenate(([len(h)],h.sum(0),(h.T@h)[TRI]))
        tmp=path.with_suffix('.new.npy')
        np.save(tmp,raw);tmp.replace(path)
    return src


def basis(src,train):
    total=np.zeros(1+WIDTH+len(TRI[0]))
    for i in train:
        total+=np.load(src/f'{i}.npy')
    n=total[0];mu=total[1:1+WIDTH]/n
    cov=np.empty((WIDTH,WIDTH))
    cov[TRI]=total[1+WIDTH:]/n
    cov[TRI[1],TRI[0]]=cov[TRI]
    cov-=np.outer(mu,mu)
    var=cov.diagonal().copy()
    valid=var>np.finfo(float).eps*np.maximum(1,mu**2)
    sd=np.where(valid,np.sqrt(np.maximum(var,0)),1.)
    cov/=sd[:,None];cov/=sd[None,:]
    cov[~valid,:]=0;cov[:,~valid]=0
    ev,U=eigh(cov,subset_by_index=(WIDTH-max(DS),WIDTH-1))
    assert ev[0]>0
    return mu, U[:,::-1]/sd[:,None], np.cumsum(ev[::-1])/np.trace(cov)


def project(raw,ids,v,n,mu,W,view):
    idx=np.concatenate([ids+n*j for j in range(v)])
    slots=view=='slots'
    count=45 if slots else raw.shape[1]//WIDTH
    z=np.empty((len(idx),count,W.shape[1]),dtype=float)
    flags=np.empty((len(idx),45)) if slots else None
    for off in range(0,len(idx),12):
        sample=raw[idx[off:off+12]]
        h=(sample[:,:-45] if slots else sample).reshape(-1,count,WIDTH)
        out=(h-mu)@W
        if slots:
            marks=sample[:,-45:]
            assert np.all((marks==0)|(marks==1))
            out[marks.astype(bool)]=0
            flags[off:off+len(sample)]=marks
        z[off:off+len(sample)]=out
    return z,flags


def fold_models(raw,view,v,y,tr,te,mu,W,cs_by_d):
    # Dual Euclidean coordinates preserve the projected features' dot products
    # and hence the L2 penalty. No additional variance rescaling is applied.
    train,flags=project(raw,tr,v,len(y),mu,W,view)
    test,marks=project(raw,te,v,len(y),mu,W,view)
    g=flags@flags.T if flags is not None else np.zeros((len(train),len(train)))
    k=marks@flags.T if marks is not None else np.zeros((len(test),len(train)))
    predictions={};prev=0
    for d in DS:
        a=train[:,:,prev:d].reshape(len(train),-1)
        b=test[:,:,prev:d].reshape(len(test),-1)
        g+=a@a.T;k+=b@a.T
        ev,U=eigh(g)
        use=ev>max(1,ev[-1])*len(g)*np.finfo(float).eps
        scale=np.sqrt(ev[use])
        a=U[:,use]*scale
        b=(k@U[:,use])/scale
        for C in cs_by_d[d]:
            model=LogisticRegression(C=C,max_iter=1500,tol=1e-10).fit(a,np.tile(y[tr],v))
            predictions[d,C]=(model.predict_proba(b)[:,1].reshape(v,len(te)).mean(0),
                              model.predict_proba(a)[:,1].reshape(v,len(tr)).mean(0),
                              int(model.n_iter_.max()))
        prev=d
    return predictions


def run(task):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    while not (CACHE/(task+'.json')).is_file():time.sleep(10)
    rows,folds=r.study.cohort(task);aa=r.study.atlases(task)
    y=np.array([row['y'] for row in rows])
    assert len(rows)==len(set(row['key'] for row in rows))==SIZES[task]
    assert len(folds)==5 and sorted(np.concatenate(folds).tolist())==list(range(len(rows)))
    raw={view:np.load(CACHE/f'{task}-{view}.npy',mmap_mode='r') for view in ('flat','slots')}
    src=moments(task,rows,aa,raw['flat'],raw['slots'])
    plans={'fivefold':folds}
    if task=='asd':
        held=np.flatnonzero([row['site'] in ('UM_1','YALE') for row in rows]);assert len(held)==156
        plans['UM1-YALE']=[held]
    for protocol,blocks in plans.items():
        for i,te in enumerate(blocks):
            folder=ROOT/'private-node'/task/protocol
            folder.mkdir(exist_ok=True,parents=True)
            dest=folder/f'fold{i}.json'
            if dest.exists():continue
            te=np.asarray(te);tr=np.setdiff1d(np.arange(len(y)),te)
            bank={};inner_var=[];iterations={}
            for ti,vi in StratifiedKFold(3,shuffle=True,random_state=25).split(tr,y[tr]):
                mu,W,ratio=basis(src,tr[ti]);inner_var.append([float(ratio[d-1]) for d in DS])
                for view,x in raw.items():
                    v=len(aa) if view=='slots' else 1
                    fits=fold_models(x,view,v,y,tr[ti],tr[vi],mu,W,{d:CS for d in DS})
                    for (d,C),(p,_,n_iter) in fits.items():
                        key=(view,d,C)
                        bank.setdefault(key,np.full(len(tr),np.nan))[vi]=p
                        iterations.setdefault(key,[]).append(n_iter)
            mu,W,var=basis(src,tr);out={}
            for view,x in raw.items():
                v=len(aa) if view=='slots' else 1
                chosen={d:[max(CS,key=lambda C:roc_auc_score(y[tr],bank[view,d,C]))] for d in DS}
                fits=fold_models(x,view,v,y,tr,te,mu,W,chosen)
                for (d,C),(p,p_train,n_iter) in fits.items():
                    inn=bank[view,d,C];fpr,tpr,tau=roc_curve(y[tr],inn);cut=tau[np.argmax(tpr-fpr)]
                    hard=p>=cut;auc=roc_auc_score(y[te],p);train=roc_auc_score(y[tr],p_train)
                    out[f'{view}-{d}']=dict(d=d,C=C,C_boundary=boundary(C,CS),variance=var[d-1],
                        inner_variance=[vs[DS.index(d)] for vs in inner_var],
                        AUC=auc,ACC=np.mean(hard==y[te]),SEN=hard[y[te]==1].mean(),SPE=(~hard[y[te]==0]).mean(),
                        train_AUC=train,gap=train-auc,train_loss=log_loss(y[tr],p_train),
                        inner_loss=log_loss(y[tr],inn),inner_AUC=roc_auc_score(y[tr],inn),
                        outer_loss=log_loss(y[te],p),threshold=float(cut) if np.isfinite(cut) else 'infinity',
                        iterations=n_iter,inner_iterations=iterations[view,d,C],seed=11,prob=p.tolist())
            r.write(dest,dict(arm=ARM,task=task,protocol=protocol,fold=i,n_train=len(tr),n_test=len(te),
                              person=[rows[j]['key'] for j in te],y=y[te].tolist(),results=out))
            print(task,protocol,i,'verified',flush=True)

if __name__=='__main__':
    os.umask(0o077);run(sys.argv[1])
