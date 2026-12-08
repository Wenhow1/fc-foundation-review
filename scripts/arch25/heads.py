"""Fit on source cohorts only and export compact frozen linear score functions."""
import hashlib,os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from build import Xmain
import classify as c
B=c.FC/'runs/arch25';D=B/'private/heads';D.mkdir(exist_ok=True)
for t in ('adhd','asd'):
    spec,rows,_,views=c.data(t);y=np.asarray([p['y'] for p in rows]);tr=np.arange(len(y))
    assert len(y)=={'adhd':543,'asd':917}[t]
    for arm in ['raw']+[f'{f}_{s}' for f in ('constant','S2') for s in (11,12,13)]:
        dest=D/f'{t}-{arm}.npz'
        if dest.exists():continue
        seed=arm.split('_')[-1]
        if arm.startswith('S2'):
            x=np.load(c.BASE/'private'/f'V4_{seed}'/t/'features.npy',mmap_mode='r')
        else:x=Xmain(t,'raw' if arm=='raw' else f'V4_{seed}',rows,views)
        check,params=c.linear(x,y,tr,tr[:4],c.exp.nested(rows,tr),False,False)
        reg=params['regularization'];cut=c.youden(y,c.innerprob(x,rows,y,tr,reg))
        scaler=StandardScaler().fit(x);z=scaler.transform(x).astype(np.float64);dim=z.shape[1]
        eig,u=np.linalg.eigh((z@z.T)/dim);ok=eig>max(1,eig[-1])*1e-12
        u=u[:,ok];eig=eig[ok];clf=LogisticRegression(C=reg,max_iter=1000).fit(u*np.sqrt(eig),y)
        weight=(z.T@(u@(clf.coef_[0]/np.sqrt(eig))))/dim/scaler.scale_
        bias=float(clf.intercept_[0]-scaler.mean_@weight)
        np.testing.assert_allclose(expit(x[:4]@weight+bias),check[:,1],rtol=0,atol=1e-5)
        tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,weight=weight,bias=bias,cut=cut,C=reg)
        os.replace(tmp,dest);print(t,arm,'head frozen',flush=True)
