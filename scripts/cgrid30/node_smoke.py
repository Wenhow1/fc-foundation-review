import tempfile
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from node import basis,project,fold_models,TRI,WIDTH,DS

rng=np.random.default_rng(11)
with tempfile.TemporaryDirectory() as folder:
    p=Path(folder);nodes=rng.normal(size=(18,16,WIDTH))
    for i,h in enumerate(nodes):
        np.save(p/f'{i}.npy',np.r_[len(h),h.sum(0),(h.T@h)[TRI]])
    tr=np.arange(12);te=np.arange(12,18);y=np.arange(18)%2
    mu,W,var=basis(p,tr)
    std=StandardScaler().fit_transform(nodes[tr].reshape(-1,WIDTH))
    ref=PCA(n_components=128,svd_solver='full').fit(std)
    np.testing.assert_allclose(var,ref.explained_variance_ratio_.cumsum(),atol=1e-9)
    flags=np.zeros((18,45));flags[:,0]=1
    pooled=np.tile(nodes[:,0:1,:],(1,45,1));pooled[:,0]=0
    slots=np.c_[pooled.reshape(18,-1),flags]
    z,marks=project(slots,te,1,18,mu,W,'slots')
    assert np.all(z[:,0]==0) and np.all(marks[:,0]==1)
    x=nodes.reshape(18,-1)
    result=fold_models(x,'flat',1,y,tr,te,mu,W,{d:[1.] for d in DS})
    direct=((nodes-mu)@W[:,:8]).reshape(18,-1)
    lr=LogisticRegression(C=1.,max_iter=1500,tol=1e-10).fit(direct[tr],y[tr])
    np.testing.assert_allclose(lr.predict_proba(direct[te])[:,1],result[8,1.][0],atol=1e-7)
print('Shared node PCA, direct LR and empty-slot checks passed')
