"""CPU-only downstream sample-efficiency and leave-institution-out experiment."""
import argparse
import csv
import hashlib
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

from common import FC,RUN,PRIVATE,PUBLIC,REPO,read,dump
from cohorts import digest,assign,check_folds
from inputs import Encoder,blueprint
from statistics24 import linear
from worker import model_factory
from candidate import s2_factory,S2_SHA
from preflight import data,c5

ROOT=FC/"runs/task34"
OUT=ROOT/"reports/downstream_fewshot_loso"
BANK=ROOT/"private"
TASKS=("asd","adhd","sz_pooled")
MODELS=("raw_fc","C0","C5","V4","V4_S2")
RATIOS=(10,25,50,100)
SEEDS=(3401,3402,3403,3404,3405)
C0_SHA="71592604266a4ce543de501679ccc88948e505e28aaf1fcc8e8a7ab3631461ed"

def save_npz(path,**arrays):
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,**arrays)
    tmp.replace(path)

def institution(site):
    if site in ("LEUVEN_1","LEUVEN_2","UCLA_1","UCLA_2","UM_1","UM_2"):
        return site.rsplit("_",1)[0]
    return site

def train_order(rows,train,seed,k):
    rng=np.random.default_rng(np.random.SeedSequence([seed,k]))
    strata=defaultdict(list)
    for i in train:
        strata[rows[i]["site"],rows[i]["y"]].append(i)
    ranked=[]
    for _,people in sorted(strata.items()):
        n=len(people)
        slots=(np.arange(n)+rng.random())/n
        ranked.extend(zip(slots,rng.permutation(people)))
    return np.array([i for _,i in sorted(ranked)],dtype=int)

def nested(rows,ids,loso=False):
    local=[rows[i] for i in ids]
    if loso:
        groups=np.array([institution(r["site"]) for r in local])
        inner=StratifiedGroupKFold(3,shuffle=True,random_state=25)
        parts=[]
        for a,b in inner.split(ids,[r["y"] for r in local],groups):
            assert not set(groups[a])&set(groups[b])
            parts.append(b.tolist())
    else:
        parts=assign(local,3,25)
    check_folds(local,parts,False)
    return [(np.setdiff1d(ids,ids[f]),ids[f]) for f in parts]

def features(task,model,rows,views,folder):
    if model=="raw_fc":
        iu=np.triu_indices(len(views[0][0]),1)
        return np.stack([v[0].numpy()[iu] for v in views])
    if model=="C0":
        checkpoint=FC/"ckpt/task18_preflight_673aac7/runs/s11/epoch_020.pt"
        sha=digest(checkpoint)
        assert sha==C0_SHA
        make=lambda:Encoder(*blueprint(checkpoint))
    elif model=="V4_S2":
        sha=S2_SHA
        make=lambda:s2_factory()(True)
    else:
        rd=1 if model=="C5" else 2
        sha=digest(c5(11)) if rd==1 else read(FC/"handoff/mv_winner_seed11.json")["sha256"]
        make=lambda:model_factory("probe",11,rd)(True)
    local=folder/"features.npy"
    path=local
    if model in ("C5","V4"):
        rd=1 if model=="C5" else 2
        prior=PRIVATE/f"fits/t30-r{rd}-{task}-probe-s11/features.npy"
        if prior.is_file():
            path=prior
    enc=make().eval()
    n,w=len(views),len(views[0][0])*enc.width
    with torch.inference_mode():
        if not path.exists():
            tmp=local.with_suffix(".partial.npy")
            marker=folder/"feature_progress.json"
            if tmp.exists() and marker.exists():
                rec=read(marker)
                assert rec["checkpoint"]==sha and rec["roster"]==digest(PRIVATE/(task+".json"))
                a=np.lib.format.open_memmap(tmp,mode="r+")
                start=rec["encoded"]
            else:
                a=np.lib.format.open_memmap(tmp,mode="w+",dtype="float32",shape=(n,w))
                start=0
            for i in range(start,n):
                a[i]=enc(views[i]).flatten().numpy()
                if (i+1)%25==0 or i+1==n:
                    a.flush()
                    dump(marker,dict(checkpoint=sha,roster=digest(PRIVATE/(task+".json")),encoded=i+1,total=n))
            del a
            tmp.replace(local)
        a=np.load(path,mmap_mode="r")
        assert a.shape==(n,w) and np.isfinite(a).all()
        # Historical GPU embeddings: verify checkpoint, frozen row order and CPU numerical agreement.
        ids=np.random.default_rng(34).choice(n,size=3,replace=False)
        delta=[]
        for i in ids:
            expected=enc(views[i]).flatten().numpy()
            np.testing.assert_allclose(a[i],expected,atol=8e-4,rtol=3e-4)
            delta.append(float(np.max(np.abs(a[i]-expected))))
    dump(folder/"features.json",dict(checkpoint=sha,roster=digest(PRIVATE/(task+".json")),source=str(path),
         feature_sha256=digest(path),shape=list(a.shape),max_spot_error=max(delta)))
    return a

def do_fit(path,X,rows,y,tr,te,loso=False):
    assert not np.intersect1d(tr,te).size
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["tr"],tr)
            np.testing.assert_array_equal(z["te"],te)
            return z["p"]
    preds,choice=linear(X,y,tr,te,nested(rows,tr,loso),False,False)
    p=preds[:,1]
    assert np.isfinite(p).all()
    save_npz(path,tr=tr,te=te,p=p,C=choice["regularization"])
    return p

def run(task,model):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or os.getpriority(os.PRIO_PROCESS,0)<=0:
        raise ValueError("Use low-priority CPU launcher")
    torch.set_num_threads(1)
    spec,rows,folds,views=data(task)
    folder=BANK/task/model
    folder.mkdir(parents=True,exist_ok=True)
    y=np.array([r["y"] for r in rows])
    X=features(task,model,rows,views,folder)
    del views
    ids=np.arange(len(rows))
    for pct in RATIOS:
        if (folder/f"oof_{pct}.npz").exists():
            continue
        oof=np.full((5,len(y)),np.nan)
        for k,fold in enumerate(folds):
            te=np.asarray(fold);train=np.setdiff1d(ids,te)
            for j,seed in enumerate(SEEDS):
                if pct==100 and j:
                    oof[j,te]=oof[0,te]
                    continue
                order=train_order(rows,train,seed,k)
                n=int(np.floor(len(train)*pct/100+.5))
                tr=np.sort(order[:n])
                oof[j,te]=do_fit(folder/f"few_{pct}_{k}_{j}.npz",X,rows,y,tr,te)
        assert np.isfinite(oof).all()
        save_npz(folder/f"oof_{pct}.npz",p=oof)
        print(task,model,pct,"finished",flush=True)
    if task=="asd":
        site=np.array([institution(r["site"]) for r in rows])
        for s in sorted(set(site)):
            te=ids[site==s]; counts=np.bincount(y[te],minlength=2)
            if len(te)<20 or min(counts)<5:
                continue
            tr=ids[site!=s]
            do_fit(folder/f"site_{s}.npz",X,rows,y,tr,te,True)
    dump(folder/"done.json",dict(task=task,model=model,n=len(rows),freeze=digest(PUBLIC/"freeze.json")))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=TASKS);parser.add_argument("model",choices=MODELS)
    args=parser.parse_args()
    run(args.task,args.model)
