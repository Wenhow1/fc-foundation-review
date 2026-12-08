"""Four paired frozen-feature probes. Replays scores from saved out-of-fold predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler


def nuisance(rows, cohort, target):
    female=np.array([r[2]=="F" for r in rows], dtype=float)[:,None]
    if cohort=="A01":
        age=np.array([[r[3]==v for v in ("26-30","31-35","36+")] for r in rows],dtype=float)
    else:
        age=np.array([r[3] for r in rows],dtype=float)[:,None]
    return {"sex":age,"age":female,"cognition":np.column_stack([age,female])}[target]


def fit_fold(x, y, cov, train, test, task, cfg, cov_only):
    yt,yv=y[train],y[test]
    if task=="cognition":
        adjustment=LinearRegression().fit(cov[train],yt)
        yt=yt-adjustment.predict(cov[train])
        yv=yv-adjustment.predict(cov[test])
    if cov_only and task=="cognition":
        # The residual is orthogonal to every training nuisance column by construction.
        return yv,np.full(len(test),yt.mean())
    scaler=StandardScaler().fit(x[train])
    xt=scaler.transform(x[train])
    xv=scaler.transform(x[test])
    if task=="sex":
        model=LogisticRegression(C=cfg["logistic_C"],solver="lbfgs",max_iter=1500,tol=1e-7).fit(xt,yt)
        return yv,model.predict_proba(xv)[:,1]
    model=Ridge(alpha=cfg["ridge_alpha"],solver="cholesky").fit(xt,yt)
    return yv,model.predict(xv)


def metric(y,p,task):
    if task=="sex":
        return {"AUROC":float(roc_auc_score(y,p))}
    r=float(np.corrcoef(y,p)[0,1]) if np.std(p)>1e-10 and np.std(y)>1e-10 else None
    out={"r":r}
    if task=="age":
        out["MAE_years"]=float(mean_absolute_error(y,p))
    return out


def analyze(run,name,verify):
    cfg=json.loads((run/"downstream_hcp.json").read_text())
    receipt=json.loads((run/"receipt.json").read_text())
    for fn in ("folds.private.json","people.private.json","downstream_hcp.json","features.private.npz"):
        assert hashlib.sha256((run/fn).read_bytes()).hexdigest()==receipt[fn]
    foldspec=json.loads((run/"folds.private.json").read_text())[name]
    ix=foldspec["ix"]
    all_rows=json.loads((run/"people.private.json").read_text())
    rows=[all_rows[i] for i in ix]
    cohort,task=name.split("_")[:2]
    cov=nuisance(rows,cohort,task)
    y=np.array([{"cognition":r[4],"age":r[3],"sex":int(r[2]=="F")}[task] for r in rows],dtype=float)
    perm=np.random.default_rng(cfg["label_permutation_seed"]).permutation(y)
    feature_names=["raw","cov"]+[arm+"_"+mask for mask in ("full","half") for arm in ["pre"]+["rnd"+str(s) for s in cfg["random_encoder_seeds"]]]
    preds_path=run/(name+".predictions.private.npz")
    prior=np.load(preds_path) if verify else None
    feats={}
    if not verify:
        with np.load(run/"features.private.npz") as data:
            feats={key:data[key][ix].astype(float) for key in feature_names if key!="cov"}
        feats["cov"]=cov
    per_fold=[]
    saved={}
    for rep,labels in enumerate(foldspec["fold"]):
        fold=np.asarray(labels)
        cases=[(arm,False) for arm in feature_names]
        if rep==0:
            cases.extend([("raw",True),("pre_full",True)])
        for arm,shuffled in cases:
            key=("shuffle_" if shuffled else "")+arm
            pk=f"{rep}_{key}"
            truthkey=f"{rep}_{'permuted' if shuffled else 'actual'}_y"
            predictions=np.empty(len(ix))
            truth=np.empty(len(ix))
            for f in range(cfg["folds"]):
                tr,te=np.flatnonzero(fold!=f),np.flatnonzero(fold==f)
                assert len(set(tr)&set(te))==0 and len(tr)+len(te)==len(ix)
                if verify:
                    v,p=prior[truthkey][te],prior[pk][te]
                else:
                    v,p=fit_fold(feats[arm],perm if shuffled else y,cov,tr,te,task,cfg,arm=="cov")
                    predictions[te]=p
                    truth[te]=v
                per_fold.append({"repeat":rep,"fold":f,"n":len(te),"arm":key,**metric(v,p,task)})
            if not verify:
                if truthkey in saved:
                    np.testing.assert_array_equal(saved[truthkey],truth)
                saved[pk]=predictions
                saved[truthkey]=truth
    if not verify:
        np.savez(preds_path,**saved)
    metrics=["AUROC"] if task=="sex" else ["r"]+(["MAE_years"] if task=="age" else [])
    summary={}
    pairs={}
    for m in metrics:
        values={}
        for arm in sorted({row["arm"] for row in per_fold}):
            vals=[row[m] for row in per_fold if row["arm"]==arm]
            if any(v is None for v in vals):
                continue
            values[arm]=np.array(vals).reshape(-1,cfg["folds"])
        for mask in ("half","full"):
            values["random_"+mask]=np.mean([values[f"rnd{s}_{mask}"] for s in cfg["random_encoder_seeds"]],axis=0)
        summary[m]={arm:float(a.mean()) for arm,a in values.items()}
        pairs[m]={}
        for a,b in (("pre_full","random_full"),("pre_half","random_half"),("pre_full","raw"),("raw","cov")):
            if a in values and b in values:
                delta=(values[a]-values[b]).mean(axis=1)
                pairs[m][a+" minus "+b]={"mean":float(delta.mean()),"by_repeat":delta.tolist()}
    report={"target":name,"people":len(rows),"split_sha256":receipt["folds.private.json"],"summary":summary,"paired":pairs,"folds":per_fold}
    dest=run/(name+".json")
    if verify:
        assert report==json.loads(dest.read_text())
    else:
        dest.write_text(json.dumps(report,allow_nan=False)+"\n")
    print(name,"verified" if verify else "completed",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("task")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    analyze(args.run,args.task,args.verify)
