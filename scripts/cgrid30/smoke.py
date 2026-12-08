import tempfile
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import fit

rng=np.random.default_rng(53)
x=rng.normal(size=(96,35));x[:,0]=1
tr=np.arange(72);te=np.arange(72,96);y=np.tile([0,1],48)
a,z=fit.scaled_pca(x,tr,te)
scaler=StandardScaler().fit(x[tr])
pca=PCA(svd_solver='full').fit(scaler.transform(x[tr]))
ref=pca.transform(scaler.transform(x[te]))[:,:z.shape[1]]
np.testing.assert_allclose(z@z.T,ref@ref.T,atol=1e-9)
changed=x.copy();changed[te]+=10
a2,_=fit.scaled_pca(changed,tr,te)
np.testing.assert_allclose(a@a.T,a2@a2.T,atol=1e-9)
with tempfile.TemporaryDirectory() as folder:
    fit.ROOT=Path(folder);rows=[dict(key=str(i)) for i in range(96)]
    for mode in ('LR','PCA'):
        fit.one('demo','flat',mode,'fivefold',0,tr,te,rows,y,1,x,x@x.T)
        fit.one('demo','flat',mode,'fivefold',0,tr,te,rows,y,1,x,x@x.T)
    assert len(list(fit.ROOT.rglob('fold0.json')))==2
print('Nested LR and PCA smoke passed, including scaler isolation, PCA reference and fold resume.')
