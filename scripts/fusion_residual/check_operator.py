"""Verify sample-space operators against explicit out-of-fold residual fitting."""
import numpy as np
import torch
from test_fusion import operators
rng=np.random.default_rng(397);n=17;m=7
x={k:rng.normal(size=(n+m,9)) for k in range(5)}
y=rng.normal(size=(n,13))
def predict(z,v,train,test):
    xt=z[train];mx=xt.mean(0);my=v.mean(0);xc=xt-mx
    lam=.01*np.square(xc).sum()/len(xt)
    b=np.linalg.solve(xc.T@xc+lam*np.eye(z.shape[1]),xc.T@(v-my))
    return (z[test]-mx)@b+my
k={i:torch.from_numpy(a@a.T/a.shape[1]) for i,a in x.items()}
op=operators(k,0,n,m)
tr=np.arange(n);te=np.arange(n,n+m);oof=np.zeros_like(y)
for g in np.array_split(np.random.default_rng(11).permutation(n),5):
    fit=np.setdiff1d(tr,g)
    oof[g]=predict(x[0],y[fit],fit,g)
a=predict(x[0],y,tr,te);res=y-oof
b=np.column_stack([x[i] for i in range(1,5)])
rng=np.random.default_rng(11)
order=[]
for size in (n,m):
    o=rng.permutation(size);v=np.empty(size,int);v[o]=np.roll(o,1);order.append(v)
truth=np.stack([a,a+predict(b,res,tr,te),a+predict(b,res,order[0],n+order[1]),a+predict(x[0],res,tr,te)])
actual=op@y
np.testing.assert_allclose(actual,truth,atol=1e-11,rtol=1e-11)
print('maximum difference',float(np.abs(actual-truth).max()))
