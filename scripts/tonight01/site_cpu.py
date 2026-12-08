"""Bind both scoring rosters before fitting; publish only aggregate site metrics."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from build import Xmain
from preflight import data
from raw import ARCH, fit_fold, dump
from cohorts import digest

os.umask(0o077)
ROOT=ARCH/'tonight01'
arms=['D512-2L','D512-2L-seed12','D512-2L-seed13','D1024-2L','M3','raw-lr','raw-svm']
outputs=[]
for task,sites,n_train,n_pos,n_neg in [('sz_pooled',{'COBRE'},171,52,75),('adhd',{'NI','OHSU'},416,62,65)]:
    spec,rows,_,views=data(task)
    y=np.array([r['y'] for r in rows]);keys=np.array([r['key'] for r in rows])
    te=np.flatnonzero([r['site'] in sites for r in rows]);tr=np.setdiff1d(np.arange(len(y)),te)
    assert (len(tr),int(y[te].sum()),int((y[te]==0).sum()))==(n_train,n_pos,n_neg)
    if task=='sz_pooled':assert {rows[i]['site'] for i in tr}=={'SZ_UCLA'}
    controls=sorted(te[y[te]==0],key=lambda i:hashlib.sha256(('task4|11|'+keys[i]).encode()).digest())
    keep=np.sort(np.r_[te[y[te]==1],controls[:n_pos]])
    folder=ROOT/'private'/task;folder.mkdir(parents=True,exist_ok=True)
    roster=dict(seed=11,train=keys[tr].tolist(),test=keys[te].tolist(),balanced=keys[keep].tolist())
    bind=folder/'roster.json'
    if bind.exists():assert json.loads(bind.read_text())==roster
    else:dump(bind,roster)
    for arm in arms:
        if arm.startswith('raw'):x=Xmain(task,'raw',rows,views)
        else:
            cache=ARCH/'private'/arm/task
            info=json.loads((cache/'features.json').read_text())
            assert spec['roster_sha256'] in json.dumps(info)
            x=np.load(cache/'features.npy',mmap_mode='r')
        p,meta=fit_fold(x,y,rows,tr,te,'svm' if arm=='raw-svm' else 'lr')
        h=p>=meta['threshold']
        dest=folder/(arm+'.npz')
        with dest.with_suffix('.tmp').open('wb') as f:np.savez(f,keys=keys[te],p=p,y=y[te],threshold=meta['threshold'],method=arm)
        dest.with_suffix('.tmp').replace(dest)
        dump(folder/(arm+'.json'),meta)
        for title,mask in [('all',np.ones(len(te),bool)),('balanced',np.isin(te,keep))]:
            yy=y[te][mask];hh=h[mask];sen=hh[yy==1].mean();spe=(~hh[yy==0]).mean()
            outputs.append(dict(task=task,model=arm,scoring=title,train=len(tr),test=len(yy),AUC=roc_auc_score(yy,p[mask]),ACC=(yy==hh).mean(),BA=(sen+spe)/2,SEN=sen,SPE=spe,roster_sha256=digest(bind)))
        print(task,arm,'complete',flush=True)
with (ROOT/'sites.tmp').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(outputs[0]));w.writeheader();w.writerows(outputs)
(ROOT/'sites.tmp').replace(ROOT/'sites.csv')
