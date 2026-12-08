"""Bind task-24 folds, task-40 H1 predictions and verified frozen inputs."""
import os
from pathlib import Path

import numpy as np
import torch
from build import FC, PRIVATE, Xmain, data, exp, module, read, dump
from cohorts import digest
from common import PUBLIC
from statistics24 import linear

RUN = FC / "runs/b7_heads"
TASKS = ("sz_cobre", "sz_ucla", "sz_pooled", "adhd", "asd")
ARMS = ("raw", "V4_11", "V4_12", "V4_13", "S2_11", "S2_12", "S2_13")
SEEDS = (11, 12, 13)
FREEZE = "3fd2f09efd60bc5955e405b6568a085f1b5de1c68a971537194617e6931965ec"


def directory(t, a):
    return RUN / "private" / t / a


def h1(t, a, k):
    name = f"fold{k}.npz"
    if a.startswith("S2"):
        return FC / "runs/task33_downstream/private" / a.replace("S2", "V4") / t / name
    return FC / "runs/task40/private/main" / t / a / name


def cohort(t):
    assert t in TASKS and digest(PUBLIC/"freeze.json") == FREEZE
    rows = read(PRIVATE/(t+".json"))
    assert digest(PRIVATE/(t+".json")) == read(PUBLIC/"freeze.json")[t]["roster_sha256"]
    if t=="adhd":
        assert all("NYU" not in r["site"].upper() for r in rows)
    return rows, np.array([r["y"] for r in rows])


def prepare(t, a):
    import sys
    assert t in TASKS and a in ARMS
    folder = directory(t,a)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"binding.json").exists():return
    spec, rows, folds, views = data(t)
    assert rows == cohort(t)[0] and len(folds)==5
    nroi = 116 if t=="asd" else 264
    model_hash = None
    if a.startswith("S2"):
        arm = a.replace("S2","V4")
        base = FC/"runs/task33_downstream/private"/arm/t
        marker = read(base/"features.json")
        seed = int(a.split("_")[1])
        weights = FC/"runs/task33_downstream/ckpt"/(arm+".pt")
        if not weights.exists():weights = FC/"runs"/("task32/S2" if seed==11 else "task33/"+arm)/"epoch_020.pt"
        model_hash = digest(weights)
        assert marker == dict(sha256=model_hash,roster=spec["roster_sha256"],n=len(rows))
        path = base/"features.npy"
        x = np.load(path,mmap_mode="r")
    else:
        x = Xmain(t,a,rows,views)
        if a!="raw":
            sys.path.insert(0,str(FC/"runs/task37/code"))
            native=module("b7_task37",FC/"runs/task37/code/experiment.py")
            seed=int(a.split("_")[1]); model=native.model(seed);model_hash=native.HASHES[seed]
            changed=read(FC/"runs/task30_adhd_single/private/index.json") if t=="adhd" else {}
            i=next(i for i,r in enumerate(rows) if r["key"] not in changed)
            with torch.inference_mode():
                np.testing.assert_allclose(model(views[i]).numpy().ravel(),x[i],rtol=3e-4,atol=8e-4)
        if isinstance(x,np.memmap):path=Path(x.filename)
        else:
            path=folder/"features.npy"
            temp=folder/"features.tmp.npy";np.save(temp,x);temp.replace(path)
    assert x.shape==(len(rows),nroi*(nroi-1)//2 if a=="raw" else nroi*512)
    assert np.isfinite(x).all()
    y=np.array([r["y"] for r in rows])
    for k,ids in enumerate(folds):
        with np.load(h1(t,a,k)) as z:
            train=np.setdiff1d(np.arange(len(y)),ids)
            assert np.array_equal(z["te"],ids) and np.array_equal(z["tr"],train)
            assert z["inner"].shape==train.shape and z["test"].shape==(len(ids),)
            assert all(np.isfinite(z[key]).all() for key in ("test","inner"))
            if k==0:
                ref=linear(x,y,train,np.array(ids),exp.nested(rows,train),False,False)[0][:,1]
                np.testing.assert_allclose(ref,z["test"],atol=2e-5,rtol=2e-5)
    dump(folder/"binding.json",dict(path=str(path),shape=x.shape,checkpoint=model_hash,sha256=digest(path),roster=spec["roster_sha256"]))


def save(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp.npz")
    np.savez(temp,**arrays);os.replace(temp,path)
