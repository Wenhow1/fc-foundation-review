"""Max and mean across supported AAL regions, after within-person atlas fusion."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import dev20_h1 as h
import fullwidth_topk as source


SOURCE = Path("/root/autodl-tmp/fc/runs/task6-dev20-full")
JOB = SOURCE.parent / "task6-design-region-pool-1203r1"
SIZES = {"asd": 757, "adhd": 416, "ucla": 171}
ARMS = ("channel_max", "region_mean")


def pool_one(x, supported):
    valid_ids = np.flatnonzero(supported)
    if len(valid_ids) == 0 or not np.isfinite(x[valid_ids]).all():
        raise ValueError("No finite covered region representation")
    valid = x[valid_ids]
    winner = valid_ids[np.argmax(valid, axis=0)]
    maximum = x[winner, np.arange(x.shape[1])]
    mean = valid.mean(axis=0, dtype=np.float64).astype(x.dtype)
    ties = (valid == maximum).sum(axis=0)
    return maximum, mean, winner, ties


def check_edges():
    x = np.array([[-3., -6., 1.], [0., 99., 99.], [-4., -2., 1.]])
    a,b,w,ties = pool_one(x, [True, False, True])
    np.testing.assert_array_equal(a, [-3.,-2.,1.])
    np.testing.assert_array_equal(b, [-3.5,-4.,1.])
    np.testing.assert_array_equal(w, [0,2,0])
    np.testing.assert_array_equal(ties, [1,1,2])
    try:
        pool_one(x, [False,False,False])
    except ValueError:
        return
    raise AssertionError("An empty person should have no prediction")


def representations(task, private):
    receipt = h.read(SOURCE / "feature-status" / (task+"-binding.json"))
    h.check(receipt["checkpoint_sha256"] == source.ENCODER, "Incorrect upstream E20")
    rows, banks = source.load_bank(SimpleNamespace(source=SOURCE,mode="train",task=task))
    bank = banks["R"]
    del banks
    h.check(len(rows)==SIZES[task], "Unexpected roster size")
    tensors, winners, tie_counts = {arm:[] for arm in ARMS}, [], []
    for x, mask in zip(bank.values,bank.mask):
        a,b,w,t = pool_one(x,mask)
        tensors["channel_max"].append(a)
        tensors["region_mean"].append(b)
        h.check(np.all(mask[w]) and len(w)==h.WIDTH, "Max selected invalid region")
        winners.append(w)
        tie_counts.append(t)
    # A complete per-person count vector and channel-to-region mapping. Both remain private.
    counts = np.stack([np.bincount(w,minlength=h.NREG) for w in winners])
    ties = np.stack(tie_counts)
    h.check((counts.sum(1)==h.WIDTH).all(), "Incorrect per-person channel counts")
    dest = private/"max_region_attribution.private.npz"
    tmp = private/"max_region_attribution.next.npz"
    np.savez_compressed(tmp,person=np.array([r["key"] for r in rows]),
                        source_roi_1based=(np.stack(winners)+1).astype(np.uint8),
                        counts=counts.astype(np.uint16),tied_regions_per_channel=ties.astype(np.uint8),
                        support=bank.mask,aal116_labels=np.asarray(source.LABELS))
    tmp.replace(dest)
    return rows,{name:np.stack(v) for name,v in tensors.items()}


def fit_once(values, y, train, ev, cs):
    ids = np.arange(len(y))
    a,b,ti,ei = h.coordinates(values,ids,np.ones(len(ids)),train,ev)
    h.check(np.array_equal(train,ti) and np.array_equal(ev,ei),"Changed split ordering")
    out = {}
    for c in cs:
        model = LogisticRegression(C=c, solver="lbfgs",max_iter=20000,tol=1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            model.fit(a,y[train])
        p = model.predict_proba(b)[:,1]
        out[c] = dict(p=p.tolist(), train=h.metrics(y[train],model.predict_proba(a)[:,1],.5),
                      assessed=h.metrics(y[ev],p,.5), n_iter=int(model.n_iter_[0]))
    return out


def run(task, root):
    private=root/"private"
    private.mkdir(exist_ok=True)
    rows, reps = representations(task,private)
    y, keys, folds = (np.array([r[k] for r in rows]) for k in ("y","key","fold"))
    groups=np.array([r.get("group") or r["key"] for r in rows])
    binding=dict(task=task, code=h.digest(Path(__file__).read_bytes()), data=source.BANKS[task],
                 upstream=source.ENCODER, manifest=source.MANIFEST, protocol=h.digest((JOB/"code/protocol.md").read_bytes()),
                 helpers={Path(p).name:h.digest(Path(p).read_bytes()) for p in (source.__file__,h.__file__)})
    sig=h.digest(h.serialize(binding))
    receipt=root/"binding.json"
    if receipt.exists():
        h.check(h.read(receipt)==binding,"Incompatible previous fit")
    else:
        h.write(receipt,binding)
    for fold in range(5):
        tr,te=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
        reference=h.read(SOURCE/"region-width-check"/task/f"fold{fold}.private.json")
        h.check(reference["bank"]==source.BANKS[task] and reference["ids"]==keys[te].tolist()
                and reference["y"]==y[te].tolist(),"Unmatched LR comparison")
        parts=h.inner_partition(tr,y,groups)
        for x1,x2 in zip(parts,h.inner_partition(tr,y,keys)):
            h.check(all(np.array_equal(a,b) for a,b in zip(x1,x2)), "Different inner folds")
        for arm in ARMS:
            path=private/f"{arm}-fold{fold}.json"
            if path.exists():
                h.check(h.read(path)["fingerprint"]==sig,"Stale fold")
                continue
            oof={c:np.full(len(rows),np.nan) for c in h.CS}
            traces=[]
            for i,(a,b) in enumerate(parts):
                evaluations=fit_once(reps[arm],y,a,b,h.CS)
                for c,res in evaluations.items():
                    h.check(np.isnan(oof[c][b]).all(),"Duplicate inner prediction")
                    oof[c][b]=res["p"]
                    traces.append(dict(split=i,C=c,n_iter=res["n_iter"],training=res["train"],validation=res["assessed"]))
            h.check(all(np.isfinite(p[tr]).all() and np.isnan(p[te]).all() for p in oof.values()),
                    "Inner OOF escaped training group")
            c=max(h.CS,key=lambda value:roc_auc_score(y[tr],oof[value][tr]))
            threshold=h.threshold(y[tr],oof[c][tr])
            res=fit_once(reps[arm],y,tr,te,[c])[c]
            h.write(path,dict(fingerprint=sig,arm=arm,fold=fold,seed=11,ids=keys[te].tolist(),y=y[te].tolist(),
                       prob=res["p"], C=c, cut=threshold,n_iter=res["n_iter"], training_end=res["train"],
                       inner_oof=dict(ids=keys[tr].tolist(),y=y[tr].tolist(),p=oof[c][tr].tolist(),
                                      metrics=h.metrics(y[tr],oof[c][tr],threshold)),inner_traces=traces,
                       summary=h.metrics(y[te],res["p"],threshold)))
        h.write(root/"progress.json",dict(completed_folds=fold+1,total=5))
    h.write(root/"done.json",dict(n=len(rows),folds=5,seed=11,fingerprint=sig,
                                  attribution_sha256=h.digest((private/"max_region_attribution.private.npz").read_bytes())))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=SIZES)
    args=parser.parse_args()
    os.umask(0o077)
    root=JOB/args.task
    root.mkdir(exist_ok=True)
    with (root/"worker.lock").open("a") as lock, threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_edges()
        run(args.task,root)
