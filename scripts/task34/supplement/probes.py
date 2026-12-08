"""Task 29's own model and graph builder, including its per-atlas shuffled memberships."""
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import engine as native
from common import FC,HANDOFF,PRIVATE,PUBLIC,read,dump
from inputs import cohort
from cohorts import digest,assign,check_folds
from inputs import SelfPairReadout
from statistics24 import linear

ROOT=FC/"runs/task34/v4_probe_pairs"
BANK=ROOT/"private"
OUT=ROOT/"reports/v4_probe_pairs"
TASKS=("asd","adhd","sz_cobre","sz_ucla","sz_pooled")
HASHES={"V4_12":"d4fad134db3e06d8e12c2837f0a2470012101857f2e20d4499056b468afb4736",
        "V4_13":"c1f0b6a5001e07112e63f9b0a6b708973ba0496a3ea9a584cf450d82f8f2af59",
        "V4_11_random":"e8a2c27fa18315fedc1d25fda3aa1feafed5b1ce0c7db28669b68edbcede441a"}
GROUP={t:("sz_pooled" if t.startswith("sz_") else t) for t in TASKS}

def data(task):
    return cohort(FC/"data/coordinate_v2_task17/revision-6ibr87eg",PRIVATE,PUBLIC,task)

def writer(path,**values):
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,**values)
    tmp.replace(path)

def encoder(arm):
    path=FC/"runs/task29/confirm"/arm/"epoch_020.pt"
    assert digest(path)==HASHES[arm]
    ck=torch.load(path,map_location="cpu",weights_only=False)
    c=ck["config"]
    seed=int(arm.split("_")[1]);shuffled=arm.endswith("_random")
    assert c==native.specification("V4",seed,shuffled) and ck["step"]==82260 and len(ck["history"])==20
    h=read(HANDOFF)
    assert h["scale_names"]==c["scales"]
    for source in h["matrices"].values():
        assert digest(Path(source["index"]))==source["sha256"]
    m=native.build_model(c)
    m.load_state_dict(ck["model"],strict=True)
    m.encoder.decoder=SelfPairReadout()
    return c,m.eval()

def paths(group,arm):
    d=BANK/group/arm
    d.mkdir(parents=True,exist_ok=True)
    return d

@torch.inference_mode()
def extract(group,arm):
    torch.set_num_threads(1)
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.getpriority(os.PRIO_PROCESS,0)>0
    spec,rows,_,views=data(group)
    d=paths(group,arm)
    target=d/"features.npy"
    marker=d/"features.json"
    binding=dict(checkpoint=HASHES[arm],roster=spec["roster_sha256"],arm=arm)
    if target.is_file():
        meta=read(marker)
        assert all(meta[k]==v for k,v in binding.items()) and meta["encoded"]==len(rows)
        return
    c,m=encoder(arm)
    tmp=d/"partial.npy"
    shape=(len(rows),len(views[0][0])*c["width"])
    if tmp.exists() and marker.exists():
        meta=read(marker)
        assert all(meta[k]==v for k,v in binding.items())
        x=np.lib.format.open_memmap(tmp,mode="r+");start=meta["encoded"]
    else:
        x=np.lib.format.open_memmap(tmp,mode="w+",dtype="float32",shape=shape);start=0
    assert x.shape==shape
    for i in range(start,len(rows)):
        fc,xyz,cell=views[i]
        graph=native.graph(c,cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
        idx=torch.arange(len(fc)).expand(2,-1)
        x[i]=m(graph,idx).numpy()
        assert np.isfinite(x[i]).all()
        if (i+1)%20==0 or i+1==len(rows):
            x.flush()
            dump(marker,dict(binding,encoded=i+1,total=len(rows)))
    del x
    tmp.replace(target)

def fit(task,arm):
    group=GROUP[task];src=paths(group,arm)
    rows=read(PRIVATE/(group+".json"));meta=read(src/"features.json")
    assert meta["checkpoint"]==HASHES[arm] and meta["roster"]==digest(PRIVATE/(group+".json"))
    idx={r["key"]:i for i,r in enumerate(rows)}
    spec,sub,folds,views=data(task);del views
    keys=[r["key"] for r in sub]
    X=np.load(src/"features.npy",mmap_mode="r")
    if task!=group:
        X=X[[idx[key] for key in keys]]
    y=np.array([r["y"] for r in sub])
    d=paths(task,arm)
    for k,part in enumerate(folds):
        te=np.array(part);tr=np.setdiff1d(np.arange(len(y)),te)
        path=d/f"fold{k}.npz"
        if path.exists():
            with np.load(path) as z:
                assert z["keys"].tolist()==[keys[i] for i in te] and np.array_equal(z["y"],y[te])
            continue
        local=[sub[i] for i in tr]
        parts=assign(local,3,25)
        check_folds(local,parts,False)
        inner=[(np.setdiff1d(tr,tr[ix]),tr[ix]) for ix in parts]
        p,params=linear(X,y,tr,te,inner,False,False)
        assert np.allclose(p.sum(1),1) and np.isfinite(p).all()
        writer(path,keys=[keys[i] for i in te],y=y[te],p=p,C=params["regularization"])
    dump(d/"fit.json",dict(n=len(y),folds=5,checkpoint=HASHES[arm],freeze=digest(PUBLIC/"freeze.json")))

if __name__=="__main__":
    group,arm=sys.argv[1:]
    extract(group,arm)
    for task in TASKS:
        if GROUP[task]==group:
            fit(task,arm)
    print(group,arm,"complete",flush=True)
