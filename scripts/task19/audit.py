"""CPU diagnostics for the registered training FCs, fixed validation and UCLA readout."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np

D=Path(__file__).resolve().parent
Q=D.parent
sys.path.insert(0,str(Q))
from external16.protocol import digest,read,write
from frozen_checkpoint import T,base,bind,inputs,torch
from native import f,h,legacy
from v2_release import GEOMETRY
from v2_train import Clean

BASELINE='C3ns-s11-half'


def qtile(x):
    return np.quantile(x,[.25,.5,.75]).tolist()


def low_rows(fc,tri):
    n=len(fc)
    x=np.asarray(fc,dtype=np.float64)
    assert x.shape==(n,n) and np.isfinite(x).all() and np.max(np.abs(x-x.T))<1e-5
    upper=x[tri]
    row=(x.sum(1)-x.diagonal())/(n-1)
    median=np.median(row)
    mad=np.median(np.abs(row-median))
    low=np.zeros(n,dtype=bool)
    if mad>0:
        low=0.67448975*(row-median)/mad < -3
    copy=x.copy()
    np.fill_diagonal(copy,-np.inf)
    largest=copy.max(1)
    np.fill_diagonal(copy,np.inf)
    low |= largest==copy.min(1)
    return [float(upper.mean()),float(upper.std()),*qtile(row),int(low.sum()),mad==0]


def distribution():
    data=Clean()
    data.use_double_holdout('Clean+ABCD',design=True)
    cache={}
    processed={}
    path=D/'fc-distribution.json'
    for i,who in enumerate(data.train,1):
        ds=who.split('/')[0]
        assert who not in data.validation
        for atlas,x,_ in data.views(who):
            n=len(x)
            if n not in cache:
                cache[n]=np.triu_indices(n,1)
            processed.setdefault((ds,atlas,n),[]).append(low_rows(x.numpy(),cache[n]))
        if i%250==0:
            write(D/'distribution-progress.json',dict(n=i,total=len(data.train),updated=time.time()))
    groups=[]
    for (ds,atlas,n),rows in sorted(processed.items()):
        x=np.asarray(rows)
        groups.append(dict(dataset=ds,atlas=atlas,regions=n,n=len(x),
                           whole_r=qtile(x[:,0]),edge_sd=qtile(x[:,1]),median_row_r=qtile(x[:,3]),
                           median_within_person_row_iqr=[float(np.median(x[:,2])),float(np.median(x[:,4]))],
                           low_rows=qtile(x[:,5]),any_low=int((x[:,5]>0).sum()),zero_mad=int(x[:,6].sum())))
    assert sum(r['n'] for r in groups if r['dataset']=='ABCD')==9092
    write(path,dict(train_n=len(data.train),roster_sha256=digest(data.split_path),groups=groups,
                    method='off-diagonal Pearson r; low row robust z<−3 or constant',completed=time.time()))
    write(D/'distribution-progress.json',dict(n=len(data.train),total=len(data.train),state='complete'))


def by_dataset(tags):
    val=T/'private/validation.json'
    ids=read(val)
    expected=read(T/'split-design/receipt.json')['validation_sha']
    assert len(ids)==191 and len(set(ids))==191 and digest(val)==expected
    anchor=read(Q/'eval'/BASELINE/'mse.private.json')
    assert anchor['keys']==ids
    idx=defaultdict(list)
    for i,k in enumerate(ids):
        idx[k.split('/',1)[0]].append(i)
    reports={}
    for tag in tags:
        r=read(Q/'eval'/tag/'mse.private.json')
        assert r['keys']==ids
        x=np.asarray(r['mse'])
        reference=np.asarray(anchor['mse'])
        rows={}
        for ds,members in sorted(idx.items()):
            v=x[members];delta=v-reference[members]
            draw=np.random.default_rng(11).integers(len(v),size=(2000,len(v)))
            rows[ds]=dict(n=len(v),mse=float(v.mean()),iqr=qtile(v),delta_vs_base=float(delta.mean()),
                          ci95=np.quantile(delta[draw].mean(1),[.025,.975]).tolist())
        summary=read(Q/'eval'/tag/'reconstruction.json')
        assert abs(float(x.mean())-summary['mse'])<1e-11
        reports[tag]=rows
    return dict(fixed_n=191,validation_sha=expected,models=reports,completed=time.time())


def cka():
    source,_=f.approved_rows(base/'development','ucla')
    _,people=h.roster(base/'development','ucla',False)
    official=read(Q/'eval/C2/ucla.private.json')
    assert len(source)==len(people)==len(set(official['keys']))==171
    lookup={r['key']:s for r,s in zip(people,source,strict=True)}
    assert set(lookup)==set(official['keys'])
    a,_,_,ap,_=bind('C2')
    b,_,_,bp,_=bind('J5-B')
    output=D/'ucla-cka.json'
    results=read(output) if output.exists() else {'n':171,'models':['C2','J5-B'],'atlas':{}}
    for atlas,n in (('AAL116sphere',116),('Power264',264)):
        if atlas in results['atlas']:
            continue
        left=np.empty((171,n*1024),dtype='float32')
        right=np.empty_like(left)
        seen=set()
        with torch.inference_mode():
            for i,key in enumerate(official['keys']):
                r=lookup[key]
                assert r['dataset']=='SZ_UCLA' and atlas in r['atlases']
                name,fc,xyz=next(iter(legacy.e.w.views(dict(r,atlases=[atlas]),legacy.e.DATA,seen)))
                assert name==atlas and len(fc)==n
                cell=r['dataset']+'/'+atlas
                g=inputs(GEOMETRY.get(cell,cell),fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)
                left[i]=a.encode([g])[0].numpy().ravel()
                right[i]=b.encode([g])[0].numpy().ravel()
                if (i+1)%20==0:
                    write(D/'cka-progress.json',dict(atlas=atlas,done=i+1,total=171))
        assert np.isfinite(left).all() and np.isfinite(right).all()
        def centered(x):
            a=np.array(x@x.T,dtype='float64')
            m=a.mean(0)
            return a-m-m[:,None]+m.mean()
        aa,bb=centered(left),centered(right)
        s=float(np.sum(aa*bb)/(np.linalg.norm(aa)*np.linalg.norm(bb)))
        assert 0<=s<=1+1e-10
        results['atlas'][atlas]=dict(n=171,regions=n,cka=s)
        results['checkpoint_sha']=dict(C2=digest(ap),J5_B=digest(bp))
        results['completed']=time.time()
        write(output,results)
    write(D/'cka-progress.json',dict(state='complete',n=171))


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='distribution':
        distribution()
    elif sys.argv[1]=='validation':
        write(D/'fixed-191.json',by_dataset(('C2','J5-B','J5-temp')))
    elif sys.argv[1]=='cka':
        cka()
    else:
        tag=sys.argv[1]
        write(Q/'eval'/tag/'by-dataset-mse.json',by_dataset((tag,)))
