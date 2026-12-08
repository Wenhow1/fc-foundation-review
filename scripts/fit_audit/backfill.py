"""Reconstruct endpoint log loss only for development predictions."""
import csv
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import log_loss
root = Path('/root/autodl-tmp/fc/runs')
out = []
def add(group, task, fold, kind, y, p):
    assert len(y)==len(p) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    out.append([group,task,fold,kind,len(y),log_loss(y,p.astype(float),labels=[0,1])])
for parent in ['arch25','task33_downstream']:
    for f in sorted((root/parent/'private').glob('*/*/fold[0-4].npz')):
        arm,task=f.parts[-3:-1]
        rows=json.loads((root/'task30/private'/(task+'.json')).read_text())
        y=np.array([r['y'] for r in rows])
        with np.load(f) as z:
            assert np.array_equal(np.setdiff1d(np.arange(len(y)),z['te']),z['tr'])
            for idx,prob,label in [('tr','inner','inner_oof'),('te','test','outer_oof')]:
                add(parent+'/'+arm,task,f.stem,label,y[z[idx]],z[prob])
for f in sorted((root/'task30/private/fits').glob('*/fold[0-4].npz')):
    with np.load(f) as z:
        if {'y','p'}<=set(z.files):
            p=z['p']
            if p.ndim==2 and p.shape[1]==2: add(f.parent.name,'task30',f.stem,'outer_oof',z['y'],p[:,1])
w=csv.writer(__import__('sys').stdout,delimiter='\t',lineterminator='\n')
w.writerow(['run','task','fold','split','n','binary_log_loss'])
w.writerows(out)
