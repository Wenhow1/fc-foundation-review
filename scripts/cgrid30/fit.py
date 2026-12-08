"""Nested R4 logistic readouts. Private files contain person-level predictions."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

import readout45 as r

ROOT=r.b/'cgrid30'
CACHE=Path('/root/fc-rebuildable-readouts/cgrid30')
ARM='D1024-2L'
CS=tuple(10.**i for i in range(-4,5))
KS=(16,32,64,128,256)
SMALL=(.01,1.,100.)
SIZES=dict(asd=874,adhd=321,sz_cobre=127,sz_ucla=171,sz_pooled=298)


def scaled_pca(x, src, dst):
    # Exact PCA through the training Gram matrix, avoiding a features-by-features covariance.
    g=np.zeros((len(src),len(src)))
    v=np.zeros((len(dst),len(src)))
    for start in range(0,x.shape[1],512):
        block=x[:,start:start+512]
        a=block[src].astype(float)
        z=block[dst].astype(float)
        mu=a.mean(0)
        a-=mu
        sd=np.sqrt(np.mean(a*a,axis=0))
        sd[sd==0]=1
        a/=sd
        z=(z-mu)/sd
        g+=a@a.T
        v+=z@a.T
    kmax=min(len(src)-1,x.shape[1],max(KS))
    vals,vec=eigh(g,subset_by_index=[len(src)-kmax,len(src)-1])
    vals,vec=vals[::-1],vec[:,::-1]
    keep=vals>max(1.,vals[0])*np.finfo(float).eps*max(len(src),x.shape[1])
    vals,vec=vals[keep],vec[:,keep]
    return vec*np.sqrt(vals),(v@vec)/np.sqrt(vals)


def path_scores(a,z,tr,y,v,ks,cs):
    target=np.tile(y[tr],v)
    out={}
    for k in ks:
        for C in cs:
            az=a[:,:k];zz=z[:,:k]
            if k and az.shape[1]<k:continue
            model=LogisticRegression(C=C,max_iter=600).fit(az,target)
            mean_prob=lambda inp:model.predict_proba(inp)[:,1].reshape(v,-1).mean(0)
            out[k,C]=(mean_prob(zz),mean_prob(az),int(model.n_iter_.max()))
    return out


def boundary(value,grid):
    return 'lower' if value==min(grid) else 'upper' if value==max(grid) else 'interior'


def one(task,view,mode,protocol,fold,tr,te,rows,y,v,x,gram):
    folder=ROOT/'private'/task/view/mode/protocol
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'fold{fold}.json'
    if dest.exists():return
    n=len(rows)
    def coords(src,dst):
        train=np.concatenate([src+j*n for j in range(v)])
        test=np.concatenate([dst+j*n for j in range(v)])
        if mode=='PCA':return scaled_pca(x,train,test)
        return r.coordinates(gram,train,test)[-2:]
    splits=StratifiedKFold(3,shuffle=True,random_state=25).split(tr,y[tr])
    ks=KS if mode=='PCA' else (None,)
    bank={}; diagnostics={}
    for ti,vi in splits:
        a,z=coords(tr[ti],tr[vi])
        for key,(p,_,iterations) in path_scores(a,z,tr[ti],y,v,ks,CS).items():
            bank.setdefault(key,np.full(len(tr),np.nan))[vi]=p
            diagnostics.setdefault(key,[]).append(iterations)
    valid={key:roc_auc_score(y[tr],p) for key,p in bank.items() if np.isfinite(p).all()}
    choices={'PCA9' if mode=='PCA' else 'LR9':max(valid,key=valid.get)}
    if mode=='LR':
        choices['LR3']=max(((None,C) for C in SMALL),key=valid.get)
    a,z=coords(tr,te);result={}
    for label,(k,C) in choices.items():
        inn=bank[k,C];fpr,tpr,taus=roc_curve(y[tr],inn)
        cut=taus[np.argmax(tpr-fpr)]
        p,p_train,iterations=path_scores(a,z,tr,y,v,(k,),(C,))[k,C]
        pred=p>=cut
        auc=roc_auc_score(y[te],p);train_auc=roc_auc_score(y[tr],p_train)
        eligible=sorted({ki for ki,c in valid if ki is not None})
        result[label]=dict(C=C,k=k,C_boundary=boundary(C,SMALL if label=='LR3' else CS),
             k_boundary=boundary(k,eligible) if eligible else None,feasible_k=eligible,
             AUC=auc,ACC=(pred==y[te]).mean(),SEN=pred[y[te]==1].mean(),SPE=(~pred[y[te]==0]).mean(),
             train_AUC=train_auc,gap=train_auc-auc,train_loss=log_loss(y[tr],p_train),
             inner_AUC=valid[k,C],inner_loss=log_loss(y[tr],inn),outer_loss=log_loss(y[te],p),
             iterations=iterations,inner_iterations=diagnostics[k,C],seed=11,n_train=len(tr),n_test=len(te),
             threshold=float(cut) if np.isfinite(cut) else 'infinity',prob=p.tolist())
    r.write(dest,dict(arm=ARM,task=task,view=view,fold=fold,protocol=protocol,
                      person=[rows[i]['key'] for i in te],y=y[te].tolist(),results=result))


def main(task):
    while not (CACHE/(task+'.json')).is_file():time.sleep(5)
    rows,folds=r.study.cohort(task);aa=r.study.atlases(task)
    assert len(rows)==len({s['key'] for s in rows})==SIZES[task]
    assert len(folds)==5 and sorted(np.concatenate(folds).tolist())==list(range(len(rows)))
    y=np.array([s['y'] for s in rows])
    plans={'fivefold':folds}
    if task=='asd':
        te=np.flatnonzero([s['site'] in ('UM_1','YALE') for s in rows]);assert len(te)==156
        plans['UM1-YALE']=[te]
    for view in ('flat','slots','mean'):
        x=np.load(CACHE/f'{task}-{view}.npy',mmap_mode='r')
        v=1 if view=='flat' else len(aa)
        assert x.shape[0]==v*len(rows)
        if view=='mean':
            a=x.astype(float)
            gram=np.zeros((len(a),len(a)))
            for j in range(0,a.shape[1],256):gram+=a[:,j:j+256]@a[:,j:j+256].T
        else:
            src=r.b/'heads29/cache'/ARM
            assert json.loads((CACHE/(task+'.json')).read_text())==json.loads((src/(task+'.json')).read_text())
            gram=np.load(src/f'{task}-{view}-gram.npy',mmap_mode='r')
        for mode in (('LR','PCA') if view!='mean' else ('LR',)):
            for protocol,blocks in plans.items():
                for i,te in enumerate(blocks):
                    tr=np.setdiff1d(np.arange(len(y)),te)
                    one(task,view,mode,protocol,i,tr,np.asarray(te),rows,y,v,x,gram)
                    print(task,view,mode,protocol,i,flush=True)

if __name__=='__main__':main(sys.argv[1])
