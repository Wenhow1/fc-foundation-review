"""Read verified full-FC inputs and retain the varying V4 network-mean coordinates."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
import engine
from common import PRIVATE, PUBLIC, read, dump
from cohorts import digest
from inputs import cohort

FC=engine.FC
BASE=FC/'runs/network_feature_controls'
SINGLE=FC/'runs/task30_adhd_single'


def extract(task,smoke=False):
    torch.set_num_threads(1)
    spec,rows,_,views=cohort(FC/'data/coordinate_v2_task17/revision-6ibr87eg',PRIVATE,PUBLIC,task)
    n=len(rows)
    corrections={}
    if task=='adhd':
        index=SINGLE/'private/index.json'
        assert n==543 and digest(index)==read(SINGLE/'source.json')['index_sha256']
        corrections=read(index)
        assert len(corrections)==114 and set(corrections)<={r['key'] for r in rows}
    c=engine.specification('V4',11)
    assert sum(c['scale_sizes'])==488
    meta=BASE/'private'/task/'features.json'
    if not smoke and meta.exists():
        assert read(meta)['roster']==spec['roster_sha256']
        return
    tri=np.triu_indices(len(views[0][0]),1)
    indices=range(n) if not smoke else [next((i for i,r in enumerate(rows) if r['key'] in corrections),0)]
    means=[];upper=[]
    seen=set()
    for i in indices:
        fc,xyz,cell=views[i]
        if rows[i]['key'] in corrections:
            rec=corrections[rows[i]['key']];p=SINGLE/'private'/rec['file']
            assert digest(p)==rec['sha256']
            fc=torch.from_numpy(np.load(p,allow_pickle=False))
        g=engine.graph(c,cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz).fine
        features=g.x[:,5:493]
        assert features.shape==(len(fc),488) and torch.isfinite(features).all()
        if cell not in seen:
            m=torch.cat([engine.membership(cell,s,False) for s in c['scales']],dim=1)
            clean=fc.clone();clean.fill_diagonal_(0)
            mask=torch.ones_like(fc);mask.fill_diagonal_(0)
            den=mask@m
            expected=(clean@m)/torch.where(den>0,den,torch.ones_like(den))
            torch.testing.assert_close(features,expected,rtol=1e-5,atol=1e-6)
            seen.add(cell)
        means.append(features.contiguous().numpy().reshape(-1))
        upper.append(fc.numpy()[tri])
    if smoke:
        print(task,'V4 input equals full-FC weighted means',flush=True)
        return
    x=np.stack(means);vary=x.min(axis=0)!=x.max(axis=0)
    x=x[:,vary];u=np.stack(upper)
    assert vary.any() and np.isfinite(u).all()
    for arm,arr in [('network',x),('network_raw',np.concatenate((x,u),axis=1))]:
        folder=BASE/'private'/arm/task;folder.mkdir(parents=True,exist_ok=True)
        np.save(folder/'tmp.npy',arr)
        os.replace(folder/'tmp.npy',folder/'features.npy')
    dump(meta,dict(n=n,roster=spec['roster_sha256'],raw_edges=u.shape[1],
                   network_columns=int(vary.size),varying=int(vary.sum()),replaced=len(corrections)))
    print(task,'features ready',flush=True)


if __name__=='__main__':extract(sys.argv[1],len(sys.argv)>2)
