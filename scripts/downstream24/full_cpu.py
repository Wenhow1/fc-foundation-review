"""Five-fold CPU batch. Reuse person-local embeddings for the two SZ cohorts and their union."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from cohorts import SEED, assign, check_folds, digest
from inputs import Encoder, blueprint, cohort
from statistics24 import linear, metrics

TASKS = ("asd", "adhd", "sz_cobre", "sz_ucla", "sz_pooled")
SEEDS = (11, 12, 13)
BASE = Path(os.environ["FC_DATA_ROOT"])
WORK = BASE / "task24_downstream"
PUBLIC = Path(__file__).resolve().parents[2] / "configs/downstream"


def bootstrap(y, p):
    # AUC as the probability of correctly ordering a positive/negative pair.
    # Group ties once and reweight them by the multiplicities of each person draw.
    classes = p.argmax(axis=1)
    orders = [np.unique(scores, return_inverse=True)[1] for scores in p.T]
    rng = np.random.default_rng(SEED)
    stats = []
    for _ in range(2000):
        counts = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        cases = counts * (y == 1)
        controls = counts - cases
        n1, n0 = cases.sum(), controls.sum()
        if not n1 or not n0:
            continue
        auc = []
        for ranks, pos, neg in ((orders[1], cases, controls), (orders[0], controls, cases)):
            pos = np.bincount(ranks, weights=pos)
            neg = np.bincount(ranks, weights=neg)
            auc.append(pos @ (np.cumsum(neg) - .5 * neg) / (n1 * n0))
        ba = .5 * (cases[classes == 1].sum()/n1 + controls[classes == 0].sum()/n0)
        stats.append((np.mean(auc), ba))
    ci = np.quantile(stats, [.025, .975], axis=0)
    point = metrics(y, p, False)
    return {k: dict(estimate=float(point[k]), low=ci[0,i], high=ci[1,i], valid=len(stats))
            for i,k in enumerate(("AUROC","balanced_accuracy"))}


def evaluate(task, rows, folds, X, method, folder):
    y = np.array([r["y"] for r in rows])
    if set(y) != {0,1}:
        raise ValueError("This batch requires both binary labels")
    output = np.full((len(rows), 2), np.nan)
    summaries = []
    for k, fold in enumerate(folds):
        test = np.array(fold)
        train = np.setdiff1d(np.arange(len(rows)), test)
        local = [rows[i] for i in train]
        parts = assign(local, 3, SEED+1)
        check_folds(local, parts, False)
        inner = [(np.setdiff1d(train,train[part]), train[part]) for part in parts]
        pred,params = linear(X,y,train,test,inner,False,method=="raw_krr")
        if not np.isfinite(pred).all() or np.isfinite(output[test]).any():
            raise ValueError("Invalid or duplicate fold predictions")
        output[test] = pred
        summaries.append(dict(fold=k,n=len(test),metrics=bootstrap(y[test],pred),**params))
    if not np.isfinite(output).all():
        raise ValueError("Missing OOF prediction")
    keys = [r["key"] for r in rows]
    fold_no = np.empty(len(rows),dtype=int)
    for k,ix in enumerate(folds):
        fold_no[ix] = k
    np.savez(folder/f"{task}_{method}.private.npz", keys=keys, y=y, p=output, fold=fold_no)
    # Preserve the existing runner's test order (fold0..4) for identical bootstrap draws.
    ix = np.concatenate(folds)
    summaries.append(dict(fold="OOF",n=len(rows),metrics=bootstrap(y[ix],output[ix])))
    return summaries


def run(group, model, folder):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.getpriority(os.PRIO_PROCESS,0) <= 0:
        raise RuntimeError("Use the low-priority CPU entry point")
    torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    root = BASE/"coordinate_v2_task17/revision-6ibr87eg"
    _,rows,folds,views = cohort(root,WORK/"private",PUBLIC,group)
    ck_hash = None
    if model=="raw":
        iu = np.triu_indices(len(views[0][0]),1)
        X = np.stack([fc.numpy()[iu] for fc,_,_ in views])
        methods = ["raw_linear","raw_krr"]
    else:
        ck = BASE/f"task18_preflight_673aac7/runs/s{model}/epoch_020.pt"
        ck_hash = digest(ck)
        header = torch.load(ck,map_location="cpu",weights_only=False)
        if (header["seed"],header["epoch"],header["updates"]) != (int(model),20,82260):
            raise ValueError("Unexpected task 18 checkpoint")
        del header
        encoder = Encoder(*blueprint(ck)).eval()
        X = np.empty((len(rows),len(views[0][0])*encoder.width), dtype=np.float32)
        with torch.inference_mode():
            for i,view in enumerate(views):
                X[i] = encoder(view).flatten().numpy()
                if (i+1)%50==0:
                    print(f"encoded {i+1}/{len(rows)}",flush=True)
        methods = ["probe"]
        del encoder
    del views
    lookup = {r["key"]:i for i,r in enumerate(rows)}
    results = {}
    for task in (("sz_cobre","sz_ucla","sz_pooled") if group=="sz_pooled" else (group,)):
        if task==group:
            sub,subset,data = rows,folds,X
        else:
            _,sub,subset,approved = cohort(root,WORK/"private",PUBLIC,task)
            del approved
            data = X[[lookup[r["key"]] for r in sub]]
        for method in methods:
            results[f"{task}/{method}"] = evaluate(task,sub,subset,data,method,folder)
            print(task,method,"five folds complete",flush=True)
    record = dict(group=group,model=model,checkpoint_sha256=ck_hash,freeze_sha256=digest(PUBLIC/"freeze.json"),
                  nice=os.getpriority(os.PRIO_PROCESS,0),device="cpu",results=results)
    temp = folder/"results.tmp"
    temp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    temp.replace(folder/"results.json")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=["asd","adhd","sz_pooled"])
    parser.add_argument("model",choices=["raw",*map(str,SEEDS)])
    parser.add_argument("folder",type=Path)
    a=parser.parse_args()
    run(a.group,a.model,a.folder)
