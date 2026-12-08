"""Compare concatenation with separate view construction; only published geometry."""
import json
import numpy as np
import torch
import engine as e

torch.set_num_threads(1)
rng=np.random.default_rng(11)
result={}
for cortex,tian in [('Schaefer100','TianS1'),('Schaefer200','TianS4')]:
    err=0.;over=0;uncovered=0;rows=0
    cells=sorted(e.index('extra'))
    for cell in cells:
        a=e.membership(cell,cortex,False).numpy().astype('float64')
        b=e.membership(cell,tian,False).numpy().astype('float64')
        m=np.column_stack([a,b]);n=len(m)
        rows+=n;uncovered+=int((m.sum(1)==0).sum());over+=int((m.sum(1)>1+1e-5).sum())
        v=np.triu(rng.random((n,n))>.5,1);v=v|v.T
        x=rng.uniform(-1,1,(n,n));x=(x+x.T)/2*v
        def feat(w):
            den=v.astype(float)@w
            return np.divide(x@w,den,out=np.zeros_like(den),where=den>0),den,den==0
        for together,left,right in zip(feat(m),feat(a),feat(b)):
            err=max(err,float(np.abs(together.astype(float)-np.column_stack((left,right))).max()))
    assert len(cells)==26 and err<1e-7
    result[cortex+'+'+tian]=dict(cells=len(cells),columns=m.shape[1],roi_rows_counted_by_cell=rows,
        row_mass_above_one=over,uncovered_rows=uncovered,max_feature_difference=err)
print(json.dumps(result,indent=2))
