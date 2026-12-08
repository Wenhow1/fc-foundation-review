"""Paired Pearson and tangent readouts from the exact same ROI time series."""
import os,sys,json,re
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
D=Path(__file__).resolve().parent;T=D.parent/'task7-stable';sys.path.insert(0,str(T))
import dev20_h1 as h
root=Path('/data/data_repo/FC_dataset')
def spectral(x,fn):
    u,v=np.linalg.eigh(x);return (v*fn(u)[None,:])@v.T
def geometry(mats,ids):
    mu=mats[ids].mean(0)
    for iteration in range(25):
        inv=spectral(mu,lambda x:np.maximum(x,1e-12)**-.5)
        drift=np.mean([spectral(inv@x@inv,np.log) for x in mats[ids]],axis=0)
        if np.linalg.norm(drift)/np.sqrt(len(mu))<1e-6:break
        sq=spectral(mu,np.sqrt);mu=sq@spectral(drift,np.exp)@sq
    return spectral(mu,lambda x:np.maximum(x,1e-12)**-.5)
def run(task):
    dest=D/'tangent'/task;dest.mkdir(parents=True,exist_ok=True)
    rows=h.roster(D.parent/'dev20-heads',task,False)[1]
    if task=='asd':
        files={str(int(m[1])):p for p in (root/'ABIDE/processed_aal116').glob('*_TS.npy') if (m:=re.search(r'_(\d+)_TS',p.name))}
    else:
        files={p.name.split('_')[1]:p for p in (root/'SZ_UCLA/processed_ts').glob('*_TS.npy')}
    cov=[];raw=[];selected=[]
    for row in rows:
        key=row['key'].split('/')[1];p=files.get(key)
        if p is None and task=='ucla':p=files.get('sub-'+key)
        if p is None:continue
        x=np.load(p,allow_pickle=False);n=116 if task=='asd' else 264
        if x.ndim!=2 or n not in x.shape or not np.isfinite(x).all():continue
        x=x if x.shape[1]==n else x.T
        if not np.all(x.std(0)>0):continue
        x=StandardScaler().fit_transform(x);cov.append(LedoitWolf().fit(x).covariance_);raw.append(np.corrcoef(x.T));selected.append(row)
    assert len(selected)>20,(task,len(selected))
    cov=np.array(cov);raw=np.array(raw);y=np.array([r['y'] for r in selected]);fold=np.array([r['fold'] for r in selected]);keys=np.array([r['key'] for r in selected])
    for k in range(5):
        final=dest/f'fold{k}.private.json'
        if final.exists():continue
        tr=np.flatnonzero(fold!=k);te=np.flatnonzero(fold==k);logs=[];outer={}
        o={name:{c:np.zeros(len(y)) for c in h.CS} for name in ('pearson','tangent')}
        for j,(a,b) in enumerate(h.inner_partition(tr,y,keys)+[(tr,te)]):
            inv=geometry(cov,a);idx=np.r_[a,b]
            for name in o:
                v=np.array([spectral(inv@cov[i]@inv,np.log) if name=='tangent' else raw[i] for i in idx])
                upper=np.triu_indices(v.shape[1],1);v=v[:,upper[0],upper[1]];v-=v[:len(a)].mean(0);v/=np.sqrt((v[:len(a)]**2).sum(1).mean())
                candidates=h.CS if j<3 else [max(h.CS,key=lambda c:roc_auc_score(y[tr],o[name][c][tr]))]
                for c in candidates:
                    m=LogisticRegression(class_weight='balanced',C=c,max_iter=1000,tol=1e-7).fit(v[:len(a)],y[a]);p=m.predict_proba(v[len(a):])[:,1]
                    logs.append(dict(name=name,C=c,split=j,train=h.metrics(y[a],m.predict_proba(v[:len(a)])[:,1],.5),validation=h.metrics(y[b],p,.5)))
                    if j<3:o[name][c][b]=p
                    else:outer[name]=p.tolist()
        h.write(final,dict(keys=keys[te].tolist(),y=y[te].tolist(),pred=outer,history=logs))
    h.write(dest/'complete.json',dict(n=len(y),folds=5,atlas='AAL116' if task=='asd' else 'Power264'))
run(sys.argv[1])
