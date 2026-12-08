"""Prepare checkpoint-specific arrays, then run matched retrieval, transfer and stacking."""
import argparse
import importlib
import itertools
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from experiment import (BANK,SCANS,HASHES,HANDOFF,GROUPS,TASKS,atlases,group,cohort,views,
                        read,dump,digest,OUT as FIRST_OUT)
from inputs import Encoder,blueprint
from winner import WinnerEncoder,matrix_reader
from statistics24 import linear
from shared_space import membership,pool_nodes,pool_fc,gram,inner_splits,transfer,stacking

SCALES=("Schaefer100","TianS1")
WIDTHS=(100,16)
@lru_cache(None)
def mapping(cell):
    h=read(HANDOFF)
    banks=matrix_reader(h,dict(scales=SCALES,scale_sizes=WIDTHS))(cell)
    return membership(*(m.numpy() for m in banks))

def encoder(cfg):
    path=Path(cfg["checkpoint"])
    assert digest(path)==cfg["sha256"]
    if cfg.get("factory"):
        mod,fn=cfg["factory"].split(":")
        return getattr(importlib.import_module(mod),fn)(path).cpu().eval()
    ck=torch.load(path,map_location="cpu",weights_only=False)
    spec=ck.get("config",{})
    if spec.get("scales"):
        if spec.get("shuffle_all") or spec.get("shuffle_knowledge"):
            raise ValueError("Pass the checkpoint's original shuffled-geometry factory")
        net=WinnerEncoder(spec,ck["model"],matrix_reader(read(HANDOFF),spec))
    else:
        net=Encoder(*blueprint(path))
    return net.cpu().eval()

def native_folder(root,g,arm,cfg):
    if arm=="raw" or "cached" in cfg:
        return BANK/"features"/g/str(cfg.get("cached","raw"))
    return root/"private/native"/g/arm

def arrays(folder,atlases_):
    return {a:np.load(folder/(a+".npy"),mmap_mode="r") for a in atlases_}

def write_npz(path,**kw):
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,**kw)
    tmp.replace(path)

@torch.inference_mode()
def prepare(root,g,arm,cfg):
    rows,_=cohort(g)
    dest=root/"private/common"/g/arm
    dest.mkdir(parents=True,exist_ok=True)
    native=native_folder(root,g,arm,cfg)
    native.mkdir(parents=True,exist_ok=True)
    path=dest/"progress.json"
    subset=digest(BANK/(g+"-subset.json"))
    mandatory=arm=="raw" or "cached" in cfg
    if mandatory:
        meta=read(native/"progress.json")
        assert meta["encoded"]==len(rows) and meta["binding"]==dict(subset=subset,scans=SCANS,model=cfg["sha256"])
        inputs=arrays(native,atlases(g))
    binding=dict(subset=subset,checkpoint=cfg["sha256"],scans=SCANS,membership=[read(HANDOFF)["matrices"][s]["sha256"] for s in SCALES])
    state=read(path) if path.exists() else dict(binding=binding,encoded=0)
    assert state["binding"]==binding
    start=state["encoded"]
    if start==len(rows):
        return
    net=None if mandatory else encoder(cfg)
    files={}
    def store(folder,a,i,x):
        key=folder/a
        if key not in files:
            files[key]=np.lib.format.open_memmap(folder/(a+".npy"),mode="r+" if start else "w+",dtype="float32",
                                                  shape=(len(rows),x.size))
        files[key][i]=x.reshape(-1)
    for i in range(start,len(rows)):
        row=rows[i]
        sample={} if mandatory else views(row,atlases(g))
        for a in atlases(g):
            m,_=mapping(row["ds"]+"/"+a)
            n=len(m)
            if arm=="raw":
                fc=np.eye(n,dtype=np.float32)
                ij=np.triu_indices(n,1)
                fc[ij]=fc[ij[::-1]]=inputs[a][i]
                x=pool_fc(fc,m)
            else:
                if mandatory:
                    z=inputs[a][i].reshape(n,-1)
                else:
                    z=net(sample[a]).detach().cpu().numpy()
                    assert z.ndim==2 and z.shape[0]==n and np.isfinite(z).all()
                    store(native,a,i,z)
                x=pool_nodes(z,m)
            assert np.isfinite(x).all()
            store(dest,a,i,x)
        if (i+1)%25==0 or i+1==len(rows):
            for f in files.values():
                f.flush()
            dump(path,dict(binding=binding,encoded=i+1,total=len(rows)))

def load_subset(root,task,arm,cfg):
    g=group(task)
    base,_=cohort(g);rows,parts=cohort(task)
    lookup={r["key"]:i for i,r in enumerate(base)}
    ix=[lookup[r["key"]] for r in rows]
    def take(folder):
        xx=arrays(folder,atlases(task))
        return xx if ix==list(range(len(base))) else {a:v[ix] for a,v in xx.items()}
    return rows,parts,take(native_folder(root,g,arm,cfg)),take(root/"private/common"/g/arm)

def evaluate(root,task,arm,cfg):
    rows,parts,native,common=load_subset(root,task,arm,cfg)
    names=atlases(task)
    y=np.array([r["y"] for r in rows])
    d=root/"private/fits"/task/arm
    d.mkdir(parents=True,exist_ok=True)
    for a,b in itertools.combinations(names,2):
        gp=d/f"similarity-{a}-{b}.npz"
        if not gp.exists():
            aa,bb,ab=gram(common[a],common[b])
            write_npz(gp,aa=aa,bb=bb,ab=ab)
    for k,index in enumerate(parts):
        path=d/f"fold{k}.npz"
        if path.exists():
            with np.load(path) as z:
                assert z["keys"].tolist()==[rows[i]["key"] for i in index]
            continue
        te=np.array(index);tr=np.setdiff1d(np.arange(len(y)),te)
        inn=inner_splits(rows,tr)
        if arm=="raw" or "cached" in cfg:
            first=BANK/"fits"/task/str(cfg.get("cached","raw"))/f"fold{k}.npz"
            with np.load(first) as z:
                assert z["keys"].tolist()==[rows[i]["key"] for i in te]
                np.testing.assert_array_equal(z["y"],y[te])
                pred={a:z[a] for a in [*names,"concat","prob_mean"]}
        else:
            pred={a:linear(native[a],y,tr,te,inn,False,False)[0] for a in names}
            pred["prob_mean"]=np.mean(list(pred.values()),axis=0)
            pred["concat"]=linear(np.concatenate(list(native.values()),axis=1),y,tr,te,inn,False,False)[0]
        pred["stack"]=stacking([native[a] for a in names],rows,y,tr,np.column_stack([pred[a][:,1] for a in names]),inn)
        for a,b in itertools.product(names,repeat=2):
            pred[a+">"+b]=transfer(common[a],common[b],y,tr,te,inn)
        write_npz(path,keys=[rows[i]["key"] for i in te],y=y[te],**pred)
        print(task,arm,"fold",k,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("group",choices=GROUPS);p.add_argument("arm")
    args=p.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.getpriority(os.PRIO_PROCESS,0)>0
    torch.set_num_threads(1)
    cfg=read(args.root/"config.json")["arms"][args.arm]
    prepare(args.root,args.group,args.arm,cfg)
    for task in TASKS:
        if group(task)==args.group:
            evaluate(args.root,task,args.arm,cfg)
