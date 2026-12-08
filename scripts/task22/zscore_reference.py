"""Re-estimate the REST2 baseline using only per-scan-normalized Clean training FC."""
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

import numpy as np
from external16.protocol import digest, read, write
from hcp_coordinate_holdout import FAMILIES
from gps_baseline_v1 import make_mask
from task22.reconstruction import rest_inputs
from task22.registry import OUT
from task22.zscore import normalize, SCALE, torch
from v2_train import Clean

PRIVATE = D/'private'/'zscore'
REF = PRIVATE/'rest-reference.private.json'
CLEAN = '26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331'


@lru_cache(maxsize=1)
def denominator():
    receipt=read(REF)
    public=read(OUT/'zscore-reference.json')
    assert receipt['split_sha']==CLEAN and receipt['scale']==SCALE
    assert public['errors_sha']==digest(REF)
    values=np.asarray(receipt['errors'])
    assert values.shape==(72,) and np.isfinite(values).all() and (values>0).all()
    return values


def build():
    data=Clean()
    data.use_double_holdout('Clean',design=True)
    assert digest(data.split_path)==CLEAN and len(set(data.train))==len(data.train)==3717
    first,second,_,_=rest_inputs()
    held={'HCP-Aging/'+str(row['subject_key'][1]) for row in first}
    assert len(held)==72 and not held&set(data.train) and not set(data.validation)&set(data.train)
    needs=set(FAMILIES.values())
    sums={a:np.zeros((n,n),dtype=np.float64) for n,a in FAMILIES.items()}
    counts=dict.fromkeys(needs,0)
    eligible=[k for k in data.train if needs&set(data.rows[k]['atlases'])]
    for i,key in enumerate(eligible,1):
        for atlas,fc,_ in data.views(key):
            if atlas in needs:
                sums[atlas]+=normalize(fc).numpy()
                counts[atlas]+=1
        if i%200==0:
            write(OUT/'zscore-progress.json',dict(state='fitting_reference',done=i,total=len(eligible)))
    assert all(n>0 for n in counts.values())
    means={a:tot/counts[a] for a,tot in sums.items()}
    path=PRIVATE/'clean-zscore-means.npz'
    temp=path.with_suffix('.next.npz')
    np.savez(temp,**means)
    temp.replace(path)
    denominator_error=[]
    for a,b in zip(first,second,strict=True):
        per=[]
        for left,right in zip(a['views'],b['views'],strict=True):
            target=normalize(right['fc']).numpy()
            atlas=FAMILIES[len(target)]
            ij=make_mask(a,left,'validation',0).triu(1).nonzero().numpy().T
            delta=target[tuple(ij)]-means[atlas][tuple(ij)]
            per.append(np.square(delta).mean())
        denominator_error.append(float(np.mean(per)))
    receipt=dict(split_sha=CLEAN,scale=SCALE,errors=denominator_error)
    write(REF,receipt)
    write(OUT/'zscore-reference.json',dict(train_n=len(data.train),rest_n=72,overlap=0,atlas_counts=counts,
          split_sha=CLEAN,scale=SCALE,means_sha=digest(path),errors_sha=digest(REF),
          denominator=float(np.mean(denominator_error))))
    np.testing.assert_array_equal(denominator(),denominator_error)
    write(OUT/'zscore-progress.json',dict(state='complete'))


if __name__=='__main__':
    os.umask(0o077)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    with (PRIVATE/'means.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (REF.is_file() and (OUT/'zscore-reference.json').is_file()):
            build()
