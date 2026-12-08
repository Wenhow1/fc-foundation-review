from pathlib import Path
import sys
import numpy as np
import torch
from preflight import data
from cohorts import assign,check_folds,SEED
from statistics24 import linear
from factory38 import load
def run(arm):
    d=Path('/root/autodl-tmp/fc/runs/task38')/arm
    model=load(d/'last.pt');dest=d/'probes';dest.mkdir(exist_ok=True)
    for task in ('asd','adhd','sz_cobre','sz_ucla','sz_pooled'):
        p=dest/(task+'.private.npz')
        if p.exists():continue
        spec,rows,folds,views=data(task)
        with torch.inference_mode():x=np.stack([model(v).flatten().numpy() for v in views])
        y=np.array([r['y'] for r in rows]);probs=np.full(len(y),np.nan)
        for f in folds:
            te=np.array(f);tr=np.setdiff1d(np.arange(len(y)),te);local=[rows[i] for i in tr]
            parts=assign(local,3,SEED+1);check_folds(local,parts,False)
            inner=[(np.setdiff1d(tr,tr[v]),tr[v]) for v in parts]
            probs[te]=linear(x,y,tr,te,inner,False,False)[0][:,1]
        assert np.isfinite(probs).all()
        np.savez(p,y=y,p=probs,keys=[r['key'] for r in rows])
if __name__=='__main__':run(sys.argv[1])
