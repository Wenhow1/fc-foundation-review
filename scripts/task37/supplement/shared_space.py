"""Reusable alignment and probe primitives. Rows have the same unique person order."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from cohorts import assign, check_folds
from statistics24 import linear

def membership(*banks):
    """Column mass normalization pools atlas nodes into parcel means; empty parcels stay zero."""
    m=np.concatenate(banks,axis=1).astype(np.float64)
    if not np.isfinite(m).all() or (m<0).any():
        raise ValueError("Invalid soft membership")
    mass=m.sum(axis=0)
    return np.divide(m,mass,out=np.zeros_like(m),where=mass>0).astype(np.float32),mass

def pool_nodes(nodes,m):
    return m.T @ nodes

def pool_fc(fc,m):
    return m.T @ fc @ m

def unit(x):
    x=np.asarray(x,dtype=np.float64).reshape(len(x),-1)
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(norm).all() or (norm==0).any():
        raise ValueError("Undefined unit representation")
    return x/norm

def gram(a,b):
    x,y=unit(a),unit(b)
    return x@x.T,y@y.T,x@y.T

def identify(scores):
    """Expected hit rate under uniform tie-breaking at the true person's score."""
    n=len(scores)
    correct=np.diag(scores)[:,None]
    ahead=(scores>correct).sum(1)
    tied=(scores==correct).sum(1)
    return [float(np.mean(np.clip((min(k,n)-ahead)/tied,0,1))) for k in (1,5)]

def geometry(aa,bb,ab):
    n=len(aa)
    mask=~np.eye(n,dtype=bool)
    d2=lambda x:np.clip(2.-2.*x,0,4)
    distances=np.sqrt(d2(np.diag(ab)))
    kernels=[np.exp(-2*d2(x[mask])).mean() for x in (aa,bb,ab)]
    # Marginal uniformity samples an atlas equiprobably; condition on distinct people.
    unif=np.log((kernels[0]+kernels[1]+2*kernels[2])/4)
    return (dict(alignment=float(np.mean(distances**2)),uniformity=unif,
                 uniformity_A=np.log(kernels[0]),uniformity_B=np.log(kernels[1]),
                 uniformity_cross=np.log(kernels[2])),distances)

def inner_splits(rows,ids,seed=25):
    subset=[rows[i] for i in ids]
    parts=assign(subset,3,seed)
    check_folds(subset,parts,False)
    return [(np.setdiff1d(ids,ids[v]),ids[v]) for v in parts]

def transfer(a,b,y,tr,te,inner):
    if a.shape!=b.shape:
        raise ValueError("The public-space dimensions must match")
    x=np.concatenate([a[tr],b[te]],axis=0)
    lookup={i:j for j,i in enumerate(tr)}
    mapped=[(np.array([lookup[i] for i in left]),np.array([lookup[i] for i in right])) for left,right in inner]
    # The labels supplied for target rows are placeholders and are never fitted or scored.
    labels=np.r_[y[tr],np.zeros(len(te),dtype=y.dtype)]
    return linear(x,labels,np.arange(len(tr)),len(tr)+np.arange(len(te)),mapped,False,False)[0]

def stacking(data,rows,y,tr,test_prob,inner):
    pos={i:j for j,i in enumerate(tr)}
    meta=np.full((len(tr),len(data)),np.nan)
    for left,right in inner:
        nested=inner_splits(rows,left,26)
        for j,x in enumerate(data):
            p,_=linear(x,y,left,right,nested,False,False)
            meta[[pos[i] for i in right],j]=p[:,1]
    assert np.isfinite(meta).all()
    return LogisticRegression(C=1.,max_iter=1000).fit(meta,y[tr]).predict_proba(test_prob)
