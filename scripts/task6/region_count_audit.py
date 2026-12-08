"""Recalculate outer test metrics and compare refit, inner validation and outer assessment."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

ROOT=Path("/root/autodl-tmp/fc/runs/task6-region-count1203")
OLD=ROOT.parent/"task6-dev20-full"


def read(path):
    return json.loads(path.read_bytes())


def score(y,p):
    y=np.asarray(y)
    p=np.asarray(p,dtype=np.float64)
    hard=p>=.5
    return dict(AUC=roc_auc_score(y,p),loss=log_loss(y,p),ACC_05=float((hard==y).mean()),
                SEN_05=float(hard[y==1].mean()),SPE_05=float((~hard[y==0]).mean()))


def audit(task):
    reference=read(ROOT/"ops"/(task+"-readout.json"))
    rows=read(OLD/"manifest.json")["tasks"][task]
    result={}
    bootstrap={}
    for k in ("45","116","228"):
        folder=OLD/"region-width-check"/task if k=="116" else ROOT/"readouts"/task/k
        folds=[]
        rng=np.random.default_rng(11)
        bootstrap[k]=np.zeros(2000)
        for i in range(5):
            record=read(folder/f"fold{i}.private.json")
            selected=record["summary"]["C"] if k=="116" else record["C"]
            outer=score(record["y"],record["prob"])
            labels=np.asarray(record["y"])
            pred=np.asarray(record["prob"])
            n0,n1=(int(np.sum(labels==v)) for v in (0,1))
            c0=np.array([np.bincount(x,minlength=n0) for x in rng.choice(n0,(2000,n0))])
            c1=np.array([np.bincount(x,minlength=n1) for x in rng.choice(n1,(2000,n1))])
            diff=pred[labels==1,None]-pred[labels==0]
            wins=(diff>0).astype(float)+.5*(diff==0)
            bootstrap[k]+=((c1@wins)*c0).sum(1)/(n1*n0*5)
            expect=[row for row in rows if row["fold"]==i]
            assert record["ids"]==[r["key"] for r in expect] and record["y"]==[r["y"] for r in expect]
            for name,value in outer.items():
                assert abs(value-record["summary"][name])<1e-12
            traces=[r for r in record["curves"] if r["C"]==selected]
            assert [r["split"] for r in traces]==[0,1,2,3]
            refit=traces[-1]["fit"]
            assert refit["n"]==len(rows)-len(expect)
            for name,value in outer.items():
                assert abs(value-traces[-1]["assessed"][name])<1e-12
            internal={}
            for name in ("AUC","loss","ACC_05"):
                internal[name]=np.mean([r["assessed"][name] for r in traces[:3]])
            folds.append(dict(fold=i,C=selected,outer_train_n=refit["n"],outer_test_n=len(expect),
                              refit={key:refit[key] for key in ("AUC","loss","ACC_05")},
                              inner_validation=internal,outer=outer,
                              refit_iterations=int(traces[-1]["solver_steps"])))
        aggregate={phase:{key:float(np.mean([fold[phase][key] for fold in folds])) for key in ("AUC","loss","ACC_05")}
                   for phase in ("refit","inner_validation","outer")}
        for name in score([0,1],[.3,.7]):
            a=np.array([fold["outer"][name] for fold in folds])
            old=reference["means_and_sd"][k][name]
            np.testing.assert_allclose([a.mean(),a.std(ddof=1)],[old["mean"],old["fold_sd"]],rtol=0,atol=1e-12)
        result[k]=dict(features=int(k)*1024,folds=folds,means=aggregate,
                       train_minus_outer_auc=aggregate["refit"]["AUC"]-aggregate["outer"]["AUC"],
                       outer_minus_train_loss=aggregate["outer"]["loss"]-aggregate["refit"]["loss"])
    for name,source in reference["paired_auc"].items():
        left,right=name.split("-")
        ci=np.quantile(bootstrap[left]-bootstrap[right],[.025,.975])
        np.testing.assert_allclose(ci,source["percentile_ci95"],rtol=0,atol=1e-12)
    return result


if __name__=="__main__":
    output={k:audit(k) for k in ("ucla","adhd","asd")}
    print(json.dumps(output,sort_keys=True,indent=2,allow_nan=False))
