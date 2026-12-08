import os,sys
from pathlib import Path
Q=Path(__file__).resolve().parents[1];sys.path.insert(0,str(Q))
from common116 import cohorts,atlas_fc,np,torch
from external16.run import from_gram
from external16.protocol import write
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,log_loss
tr,ex,idx,_=cohorts()
rows=tr['adhd']+ex['adhd']+ex['nyu']
assert len({r['key'] for r in rows})==len(rows)
site=np.array([r['site'] for r in rows]); y=np.array([r['y'] for r in rows])
assert len(set(site))==5
x=[]
for row in rows:
    _,fc,_=atlas_fc(row,'Power264',idx,set(),None)
    x.append(fc.numpy()[np.triu_indices(264,1)])
x=np.asarray(x,dtype=float);K=x@x.T
def score(train,test,c):
    a,b=from_gram(K[np.ix_(train,train)],K[np.ix_(test,train)])
    m=LogisticRegression(C=c,class_weight='balanced',solver='newton-cholesky',max_iter=2000,tol=1e-8).fit(a,y[train])
    p=m.predict_proba(a)[:,1];q=m.predict_proba(b)[:,1]
    return q,dict(train_loss=log_loss(y[train],p),train_auc=roc_auc_score(y[train],p),train_n=len(train),val_loss=log_loss(y[test],q),val_auc=roc_auc_score(y[test],q),val_n=len(test))
report={}
for s in sorted(set(site)):
    train=np.flatnonzero(site!=s);test=np.flatnonzero(site==s)
    curves={}
    for c in 10.**np.arange(-4,5):
        curves[c]=[score(train[i],train[j],c)[1] for i,j in StratifiedKFold(3,shuffle=True,random_state=11).split(train,y[train])]
    best=max(curves,key=lambda c:np.mean([v['val_auc'] for v in curves[c]]))
    p,end=score(train,test,best)
    write(Q/'task25/private'/f'adhd-{s}.json',dict(keys=[rows[i]['key'] for i in test],p=p.tolist(),y=y[test].tolist(),inner=curves,outer=end))
    report[s]=dict(n=len(test),cases=int(y[test].sum()),C=best,auc=end['val_auc'],ba=balanced_accuracy_score(y[test],p>=.5))
    write(Q/'task25/adhd.json',report)
