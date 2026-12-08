import numpy as np
MET=['AUROC','ACC','balanced_accuracy','sensitivity','specificity','F1','PPV','NPV']
def youden(y,p):
 assert set(y)=={0,1} and np.isfinite(p).all()
 candidates=np.unique(np.r_[p,.5,np.nextafter(max(p),np.inf)])
 pos=np.sort(p[y==1]);neg=np.sort(p[y==0])
 j=(len(pos)-np.searchsorted(pos,candidates))*len(neg)-(len(neg)-np.searchsorted(neg,candidates))*len(pos)
 cand=candidates[j==j.max()]
 return cand[np.lexsort((-cand,abs(cand-.5)))[0]]
def ratio(a,b):return np.divide(a,b,out=np.full(np.shape(b),np.nan,dtype=float),where=b!=0)
def measure(y,p,h,w):
 order=np.argsort(p,kind='stable');starts=np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
 ws=w[:,order];pos=np.add.reduceat(ws*y[order],starts,axis=1);neg=np.add.reduceat(ws*(1-y[order]),starts,axis=1)
 auc=ratio((pos*(neg.cumsum(1)-.5*neg)).sum(1),pos.sum(1)*neg.sum(1))
 mat=np.stack([(y==0)&~h,(y==0)&h,(y==1)&~h,(y==1)&h],axis=1)
 tn,fp,fn,tp=(w@mat.astype(np.int32)).T
 se=ratio(tp,tp+fn);sp=ratio(tn,tn+fp)
 return np.stack([auc,ratio(tp+tn,tp+tn+fp+fn),(se+sp)/2,se,sp,ratio(2*tp,2*tp+fp+fn),ratio(tp,tp+fp),ratio(tn,tn+fn)],1),[int(t[0]) for t in (tn,fp,fn,tp)]
def weights(n):
 rng=np.random.default_rng(24);return np.vstack([np.ones(n,dtype='i'),*[np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(2000)]]).astype('i')
def statcols(x):
 row={}
 for j,m in enumerate(MET):
  v=x[1:,j];v=v[np.isfinite(v)];q=np.quantile(v,[.025,.975]) if len(v) else ('','')
  row.update({m:x[0,j] if np.isfinite(x[0,j]) else '',m+'_lo':q[0],m+'_hi':q[1],m+'_valid':len(v)})
 return row
