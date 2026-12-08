"""CPU-only matched-acquisition downstream fusion with the round-two readout."""
import json
import os
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from cohorts import TASKS as ORIGINAL, assign, check_folds, digest, read_index
from common import FC, HANDOFF, PRIVATE, PUBLIC, dump, read
from statistics24 import linear
from winner import WinnerEncoder, matrix_reader
from prepare_scans import ATLASES, FREEZE

ROOT=FC/"runs/task37"
BANK=ROOT/"private"
OUT=ROOT/"reports/downstream_atlas_fusion"
DATA=FC/"data/coordinate_v2_task17/revision-6ibr87eg"
SCANS="b6f4db062294dfd6545c4e0e006305248527eb49dc1cbdeaeefa569b9f653ffa"
HASHES={11:"77fe307fa7c43475ca662458e5d4bd0a6199689bc7d49b0d8390542fe09310ae",
        12:"d4fad134db3e06d8e12c2837f0a2470012101857f2e20d4499056b468afb4736",
        13:"c1f0b6a5001e07112e63f9b0a6b708973ba0496a3ea9a584cf450d82f8f2af59"}
TASKS=("asd","adhd","sz_cobre","sz_ucla","sz_pooled")
GROUPS=("asd","adhd","sz_pooled")
MODELS=("raw","11","12","13")

def atlases(task):
    return ATLASES[ORIGINAL[task][2][0]]

def group(task):
    return "sz_pooled" if task.startswith("sz_") else task

@lru_cache(None)
def sources():
    path=BANK/"scans.json"
    assert digest(path)==SCANS and digest(PUBLIC/"freeze.json")==FREEZE
    scans=read(path)
    assert scans["freeze"]==FREEZE
    index={r["dataset"]+"/"+r["id"]:r for r in read_index(DATA)}
    return scans,index

@lru_cache(None)
def cohort(task):
    scans,index=sources()
    spec=read(PUBLIC/"freeze.json")[task]
    p=PRIVATE/(task+".json")
    assert digest(p)==spec["roster_sha256"] and spec["atlas"]==atlases(task)[0]
    rows=[r for r in read(p) if r["key"] in scans["people"]]
    pos={r["key"]:i for i,r in enumerate(rows)}
    assert len(pos)==len(rows)
    for r in rows:
        k=r["key"]
        assert r["ds"] in ORIGINAL[task][2] and (task!="adhd" or r["site"] in ("NI","PKU","OHSU","KKI","PITT","WUSTL"))
        assert set(atlases(task))<=set(index[k]["atlases"])
    folds=[]
    for j in range(5):
        path=PUBLIC/task/f"fold{j}.txt"
        assert digest(path)==spec["files"][path.name]
        folds.append([pos[k] for k in path.read_text().splitlines() if k in pos])
    check_folds(rows,folds,False)
    return rows,folds

def freeze():
    stats={}
    for task in TASKS:
        rows,folds=cohort(task)
        priv=BANK/(task+"-subset.json")
        payload=dict(keys=[r["key"] for r in rows],folds=folds)
        if priv.exists():
            assert read(priv)==payload
        else:
            dump(priv,payload)
        stats[task]=dict(n=len(rows),cases=sum(r["y"] for r in rows),folds=list(map(len,folds)),
            original=read(PUBLIC/"freeze.json")[task]["matched"],atlases=atlases(task),
            reference=atlases(task)[0],subset_sha256=digest(priv),pretraining=dict(Counter(r["pretrain"] for r in rows)))
    scans,_=sources()
    dump(OUT/"design.json",dict(tasks=stats,source_freeze=FREEZE,scan_manifest=SCANS,checkpoints=HASHES,
         single_scan_rebuilds=sum("file" in r for r in scans["people"].values()),excluded=scans["excluded"]))

def views(row,atlas_names):
    scans,index=sources()
    k=row["key"]; src=index[k]; scan=scans["people"][k]
    p=(DATA/src["cache"]).resolve()
    assert p.is_relative_to((DATA/"people").resolve()) and digest(p)==src["sha256"]
    overrides={}
    if "file" in scan:
        alt=BANK/scan["file"]
        assert alt.parent==BANK and digest(alt)==scan["sha256"]
        with np.load(alt,allow_pickle=False) as b:
            assert set(b.files)==set(scan["replace"])
            overrides={a:b[a] for a in b.files}
    with np.load(p,allow_pickle=False) as z:
        result={}
        for a in atlas_names:
            fc=overrides[a] if a in overrides else z["fc_"+a]
            xyz=z["xyz_"+a]
            assert z["valid_"+a].all() and xyz.shape==(len(fc),3) and fc.shape==(len(xyz),len(xyz))
            assert np.isfinite(fc).all() and np.isfinite(xyz).all() and np.allclose(fc,fc.T,atol=1e-5)
            result[a]=(torch.from_numpy(fc),torch.from_numpy(xyz),row["ds"]+"/"+a)
        return result

def model(seed):
    handoff=read(HANDOFF)
    ckpath=FC/f"runs/task29/confirm/V4_{seed}/epoch_020.pt"
    assert digest(ckpath)==HASHES[seed] and handoff["sha256"]==HASHES[11]
    ck=torch.load(ckpath,map_location="cpu",weights_only=False)
    cfg=ck["config"]
    assert cfg==dict(handoff["config"],seed=seed) and ck["step"]==82260 and len(ck["history"])==20
    return WinnerEncoder(cfg,ck["model"],matrix_reader(handoff,cfg)).eval()

def vector(view,encoder):
    if encoder is None:
        fc=view[0].numpy()
        return fc[np.triu_indices(len(fc),1)]
    return encoder(view).flatten().numpy()

@torch.inference_mode()
def extract(g,arm):
    rows,_=cohort(g)
    folder=BANK/"features"/g/arm
    folder.mkdir(parents=True,exist_ok=True)
    bind=dict(subset=digest(BANK/(g+"-subset.json")),scans=SCANS,
              model="raw" if arm=="raw" else HASHES[int(arm)])
    state=folder/"progress.json"
    meta=read(state) if state.exists() else dict(binding=bind,encoded=0)
    assert meta["binding"]==bind
    start=meta["encoded"]
    if start==len(rows):
        return
    enc=None if arm=="raw" else model(int(arm))
    arrays={}
    for i in range(start,len(rows)):
        for a,item in views(rows[i],atlases(g)).items():
            x=vector(item,enc)
            assert np.isfinite(x).all()
            if a not in arrays:
                p=folder/(a+".npy")
                arrays[a]=np.lib.format.open_memmap(p,mode="r+" if start else "w+",dtype="float32",shape=(len(rows),x.size))
                assert arrays[a].shape==(len(rows),x.size)
            arrays[a][i]=x
        if (i+1)%20==0 or i+1==len(rows):
            for arr in arrays.values():
                arr.flush()
            dump(state,dict(binding=bind,encoded=i+1,total=len(rows)))

def fit(task,arm):
    rows,folds=cohort(task)
    g=group(task)
    source,_=cohort(g)
    lookup={r["key"]:i for i,r in enumerate(source)}
    ix=[lookup[r["key"]] for r in rows]
    y=np.array([r["y"] for r in rows])
    folder=BANK/"fits"/task/arm
    folder.mkdir(parents=True,exist_ok=True)
    data={}
    for a in atlases(task):
        x=np.load(BANK/"features"/g/arm/(a+".npy"),mmap_mode="r")
        data[a]=x if ix==list(range(len(x))) else x[ix]
    for k,idx in enumerate(folds):
        path=folder/f"fold{k}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                assert z["keys"].tolist()==[rows[i]["key"] for i in idx]
            continue
        te=np.asarray(idx);tr=np.setdiff1d(np.arange(len(y)),te)
        train_rows=[rows[i] for i in tr]
        parts=assign(train_rows,3,25)
        check_folds(train_rows,parts,False)
        inner=[(np.setdiff1d(tr,tr[v]),tr[v]) for v in parts]
        scores={}
        choices=[]
        for name in [*atlases(task),"concat"]:
            x=data[name] if name!="concat" else np.concatenate(list(data.values()),axis=1)
            scores[name],h=linear(x,y,tr,te,inner,False,False)
            choices.append(h["regularization"])
            del x
        scores["prob_mean"]=np.mean([scores[a] for a in atlases(task)],axis=0)
        temp=path.with_suffix(".tmp.npz")
        np.savez(temp,keys=[rows[i]["key"] for i in te],y=y[te],regularization=choices,**scores)
        temp.replace(path)
        print(task,arm,"fold",k,"complete",flush=True)

if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.getpriority(os.PRIO_PROCESS,0)>0
    torch.set_num_threads(1)
    g,arm=sys.argv[1:]
    assert g in GROUPS and arm in MODELS
    extract(g,arm)
    for task in TASKS:
        if group(task)==g:
            fit(task,arm)
