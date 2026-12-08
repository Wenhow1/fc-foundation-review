"""Replay every held-out prediction and verify the per-channel source ROI records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

RUNS=Path("/root/autodl-tmp/fc/runs")
JOB=RUNS/"task6-design-region-pool-1203r1"
ORIGINAL=RUNS/"task6-dev20-full"
GATED=RUNS/"task6-design-gated-head-1203/train"
MEASURES=("AUC","ACC_05","SEN_05","SPE_05")


def read(path):
    return json.loads(path.read_text())


def measures(y,p):
    ok=p>=.5
    assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
    return np.array([roc_auc_score(y,p),np.mean(ok==y),ok[y==1].mean(),1-ok[y==0].mean()])


def check_regions(rows, task):
    root=JOB/task
    path=root/"private/max_region_attribution.private.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==read(root/"done.json")["attribution_sha256"]
    with np.load(path,allow_pickle=False) as archive:
        assert archive["person"].tolist()==[r["key"] for r in rows]
        source_ids=archive["source_roi_1based"]
        count=archive["counts"]
        supports=archive["support"]
        ties=archive["tied_regions_per_channel"]
    width=1024
    assert source_ids.shape==(len(rows),width) and count.shape==(len(rows),116)
    for i,r in enumerate(rows):
        ds=r["key"].split("/",1)[0]
        who=hashlib.sha256(r["key"].encode()).hexdigest()
        arr=np.stack([np.load(ORIGINAL/"features"/(who+"__"+a+".npy"),allow_pickle=False) for a in r["atlases"]])
        avail=np.stack([np.load(ORIGINAL/"coverage"/(ds+"__"+a+".npy"),allow_pickle=False).astype(bool) for a in r["atlases"]])
        support=avail.any(0)
        assert np.array_equal(supports[i],support) and np.isfinite(arr).all()
        # Match float32 reduction used by original R-fusion, independently exclude all absent regions.
        mean=np.add.reduceat(arr,[0],axis=0)[0]
        mean/=np.maximum(1,avail.sum(0))[:,None]
        mean[~support]=-np.inf
        winner=np.argmax(mean,axis=0)
        assert np.array_equal(winner+1,source_ids[i])
        assert np.array_equal(np.bincount(winner,minlength=116),count[i])
        assert np.array_equal((mean==mean.max(0)).sum(0),ties[i])
    nregions=(count>0).sum(1)
    return dict(n=len(rows),channels_per_person=width,
                regions_contributing_a_max=dict(min=int(nregions.min()),median=float(np.median(nregions)),max=int(nregions.max())),
                person_channels_with_tied_max=int((ties>1).sum()))


def verify(task):
    root=JOB/task
    done=read(root/"done.json")
    rows=read(ORIGINAL/"manifest.json")["tasks"][task]
    assert len(rows)==done["n"]
    counts=check_regions(rows,task)
    names=("channel_max","region_mean","flatten_lr","gated")
    scores={k:[] for k in names}
    boot={k:np.zeros(2000) for k in names}
    rng=np.random.default_rng(11)
    seen=set()
    for fold in range(5):
        test=[r for r in rows if r["fold"]==fold]
        train_keys={r["key"] for r in rows if r["fold"]!=fold}
        keys=[r["key"] for r in test]
        y=np.array([r["y"] for r in test])
        assert not seen.intersection(keys)
        seen.update(keys)
        neg,pos=np.where(y==0)[0],np.where(y==1)[0]
        n,m=len(neg),len(pos)
        index=np.c_[rng.choice(neg,(2000,n)),rng.choice(pos,(2000,m))]
        inputs={k:read(root/"private"/f"{k}-fold{fold}.json") for k in names[:2]}
        for value in inputs.values():
            assert value["fingerprint"]==done["fingerprint"] and set(value["inner_oof"]["ids"])==train_keys
            assert len(value["inner_traces"])==27 and value["inner_oof"]["metrics"]["n"]==len(train_keys)
        inputs["flatten_lr"]=read(ORIGINAL/"region-width-check"/task/f"fold{fold}.private.json")
        g=read(GATED/task/f"fold{fold}/refit/result.private.json")["evaluated"]
        inputs["gated"]=dict(ids=g["person"],y=g["y"],prob=g["probability"],summary=g["metrics"])
        for name,r in inputs.items():
            assert r["ids"]==keys and np.array_equal(r["y"],y)
            p=np.asarray(r["prob"])
            vals=measures(y,p)
            np.testing.assert_allclose(vals,[r["summary"][k] for k in MEASURES],atol=1e-12,rtol=0)
            scores[name].append(vals)
            ranks=rankdata(p[index],axis=1)
            auc=(ranks[:,n:].sum(1)-m*(m+1)/2)/(n*m)
            for k in (0,400,800,1200,1600,1999):
                assert abs(auc[k]-roc_auc_score(y[index[k]],p[index[k]]))<1e-12
            boot[name]+=auc/5
    assert len(seen)==done["n"]
    output={}
    for name,values in scores.items():
        output[name]={k:dict(mean=float(np.mean(values,axis=0)[i]),fold_sd=float(np.std(values,axis=0,ddof=1)[i]))
                      for i,k in enumerate(MEASURES)}
    ci={k:dict(delta_auc=output["channel_max"]["AUC"]["mean"]-output[k]["AUC"]["mean"],
               ci95=np.quantile(boot["channel_max"]-boot[k],[.025,.975]).tolist()) for k in names[1:]}
    return dict(task=task,n=len(rows),folds=5,seed=11,bootstrap_reps=2000,paired_people_within_fold_and_label=True,
                measures=output,max_minus=ci,source_attribution=counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("ucla","adhd","asd"))
    print(json.dumps(verify(parser.parse_args().task),indent=2,allow_nan=False))
