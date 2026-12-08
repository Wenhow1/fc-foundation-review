"""Compare 45 and 228 explicit full-width region representations to the original 116-region R+LR."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
REF=ROOT.parent/"task6-dev20-full"
sys.path.insert(0,str(REF/"code"))
import dev20_h1 as h

MANIFEST="39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66"
CHECKPOINT="2d8ef0abf954a911e7f314de8dfff6c64157f13d51f32cad47faddcd954a4981"
BANKS={"asd":"dd1d903ca01ea2a4856d2a3101c73d237c750ec6778f877dda0a208f52e16179",
       "adhd":"464258d1f9ed4021ccf7ce07e10b15dab074baf571e2c55942181507657e13cf",
       "ucla":"329100611d8d7c576c46f871f1c25f11e9933a62f56666809de7bb2cf690ad36"}
METRICS=("AUC","ACC_05","SEN_05","SPE_05","loss","ACC_youden","SEN_youden","SPE_youden")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bank(folder, rows, k, expected):
    masks,coverage,paths,owners={},{},[],[]
    signature=hashlib.sha256()
    for i,r in enumerate(rows):
        ds=r["key"].split("/",1)[0]
        who=h.digest(r["key"].encode())
        for atlas in r["atlases"]:
            cell=ds+"__"+atlas
            if cell not in masks:
                mask=np.load(folder/"coverage"/(cell+".npy"),allow_pickle=False)
                h.check(mask.shape==(k,) and np.isin(mask,[0,1]).all(),"Invalid coverage")
                masks[cell]=mask.astype(bool)
                signature.update(h.serialize([cell,masks[cell].astype(int).tolist()]))
            coverage[len(paths)]=masks[cell]
            paths.append(folder/"features"/(who+"__"+atlas+".npy"))
            owners.append(i)
    x=np.empty((k,len(paths),1024),dtype=np.float32)
    for i,p in enumerate(paths):
        v=np.load(p,allow_pickle=False)
        h.check(v.shape==(k,1024) and v.dtype==np.float32 and np.isfinite(v).all() and
                not np.any(v[~coverage[i]]),"Invalid per-view region representation")
        signature.update(h.digest(v.tobytes()).encode())
        x[:,i]=v
    h.check(signature.hexdigest()==expected,"Extraction signed a different feature bank")
    support=np.stack(list(coverage.values()))
    owner=np.asarray(owners)
    starts=np.unique(owner,return_index=True)[1]
    covered=np.add.reduceat(support.astype(int),starts,axis=0)
    xbar=np.add.reduceat(x.transpose(1,0,2),starts,axis=0)
    xbar/=np.maximum(covered,1)[:,:,None]
    return x,owner,support,xbar,covered>0


def fit(values, y, a, b, candidates):
    ids=np.arange(len(y))
    x,z,itr,iev=h.coordinates(values,ids,np.ones(len(y)),a,b)
    h.check(np.array_equal(a,itr) and np.array_equal(b,iev),"Wrong fit or scoring order")
    out={}
    for c in candidates:
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            model=LogisticRegression(C=c,solver="lbfgs",tol=1e-8,max_iter=20000)
            model.fit(x,y[a])
        p=model.predict_proba(z)[:,1]
        out[c]=(p,dict(C=c,solver_steps=int(model.n_iter_[0]),fit=h.metrics(y[a],model.predict_proba(x)[:,1],.5),
                       assessed=h.metrics(y[b],p,.5)))
    return out


def score_target(task,k,rows,receipt):
    tag=str(k)
    x,owner,support,xbar,present=load_bank(ROOT/tag,rows,k,receipt["bank_sha256"][tag])
    ids=np.arange(len(rows))
    keys,y,folds=(np.array([r[key] for r in rows]) for key in ("key","y","fold"))
    groups=np.array([r.get("group") or r["key"] for r in rows])
    out=ROOT/"readouts"/task/tag
    out.mkdir(parents=True,exist_ok=True)
    binding=dict(task=task,regions=k,features_sha256=receipt["bank_sha256"][tag],
                 maps_fingerprint=receipt["maps_fingerprint"],manifest=MANIFEST,checkpoint=CHECKPOINT,
                 helper=sha(Path(h.__file__)),source=sha(Path(__file__)),numpy=np.__version__,
                 solver="L2 lbfgs 1e-8",Cs=list(h.CS),mode="R")
    fingerprint=h.digest(h.serialize(binding))
    bind=out/"binding.json"
    if bind.exists(): h.check(h.read(bind)==binding,"Incompatible pre-existing readout")
    else: h.write(bind,binding)
    for fold in range(5):
        tr,te=ids[folds!=fold],ids[folds==fold]
        dest=out/f"fold{fold}.private.json"
        if dest.exists():
            rec=h.read(dest)
            h.check(rec["fingerprint"]==fingerprint and rec["ids"]==keys[te].tolist(),"Unbound fit")
            continue
        parts=h.inner_partition(tr,y,groups)
        for (a,b),(a0,b0) in zip(parts,h.inner_partition(tr,y,keys)):
            h.check(np.array_equal(a,a0) and np.array_equal(b,b0),"Different inner folds from 116 reference")
        traces=[]
        oof={c:np.full(len(y),np.nan) for c in h.CS}
        for i,(a,b) in enumerate(parts+[(tr,te)]):
            tr_views=np.isin(owner,a)
            # Match dev20_fullwidth.py exactly: view-level training region means, person-level R fusion.
            mean=x[:,tr_views].sum(axis=1,dtype=np.float64)/support[tr_views].sum(0).clip(1)[:,None]
            values=(xbar-mean.astype(np.float32))*present[:,:,None]
            if i==3:
                h.check(all(np.isfinite(p[tr]).all() and np.isnan(p[te]).all() for p in oof.values()),
                        "Inner OOF does not cover exactly the outer training fold")
                selected=max(h.CS,key=lambda c:roc_auc_score(y[tr],oof[c][tr]))
                cut=h.threshold(y[tr],oof[selected][tr])
            results=fit(values.reshape(len(y),-1),y,a,b,[selected] if i==3 else h.CS)
            del values
            for c,(p,curve) in results.items():
                traces.append(dict(split=i,**curve))
                if i<3:
                    h.check(np.isnan(oof[c][b]).all(),"Duplicate inner prediction")
                    oof[c][b]=p
        h.write(dest,dict(ids=keys[te].tolist(),y=y[te].tolist(),prob=results[selected][0].tolist(),
                          C=selected,cut=cut,fingerprint=fingerprint,fold=fold,seed=11,curves=traces,
                          inner_oof=dict(ids=keys[tr].tolist(),p=oof[selected][tr].tolist(),y=y[tr].tolist()),
                          summary=h.metrics(y[te],results[selected][0],cut)))
        h.write(ROOT/"ops/readout-state.json",dict(task=task,regions=k,completed_folds=fold+1,state="running"))


def compare(task,rows):
    dest=ROOT/"readouts"/task
    base=REF/"region-width-check"/task
    base_info=h.read(base/"done.json")
    h.check(base_info["dim"]==1024 and base_info["n"]==len(rows) and base_info["bank_sha256"]==BANKS[task] and
            h.read(REF/"feature-status"/(task+"-binding.json"))["checkpoint_sha256"]==CHECKPOINT,"Wrong 116 reference")
    with (base/"fold_metrics.csv").open() as f:
        old_table={int(row["fold"]):row for row in csv.DictReader(f)}
    vals={k:[] for k in ("45","116","228")}
    boot={k:np.zeros(2000) for k in vals}
    rng=np.random.default_rng(11)
    for fold in range(5):
        test=[r for r in rows if r["fold"]==fold]
        keys=[r["key"] for r in test]
        y=np.array([r["y"] for r in test])
        neg,pos=np.where(y==0)[0],np.where(y==1)[0]
        n,m=len(neg),len(pos)
        samples=np.c_[rng.choice(neg,(2000,n)),rng.choice(pos,(2000,m))]
        for k in vals:
            rec=h.read((base if k=="116" else dest/k)/f"fold{fold}.private.json")
            h.check(rec["ids"]==keys and rec["y"]==y.tolist(),"Different outer person/label/order")
            p=np.asarray(rec["prob"])
            if k=="116":
                h.check(rec["bank"]==BANKS[task] and rec["fusion"]=="R" and rec["seed"]==11 and
                        float(old_table[fold]["C"])==rec["summary"]["C"],"Wrong 116 fold receipt")
            met=h.metrics(y,p,rec["cut"])
            for metric in METRICS:
                h.check(abs(met[metric]-rec["summary"][metric])<1e-12,"Metric not reproducible")
                if k=="116": h.check(abs(met[metric]-float(old_table[fold][metric]))<1e-12,"Historical table mismatch")
            vals[k].append([met[key] for key in METRICS])
            ranks=rankdata(p[samples],axis=1)
            auc=(ranks[:,n:].sum(1)-m*(m+1)/2)/(n*m)
            for i in (0,999,1999):
                h.check(abs(auc[i]-roc_auc_score(y[samples[i]],p[samples[i]]))<1e-12,"Bootstrap mismatch")
            boot[k]+=auc/5
    metrics={}
    for k,folds in vals.items():
        cols=np.asarray(folds)
        metrics[k]={name:dict(mean=float(cols[:,i].mean()),fold_sd=float(cols[:,i].std(ddof=1)))
                    for i,name in enumerate(METRICS)}
    paired={}
    for left,right in (("45","116"),("228","116"),("228","45")):
        paired[left+"-"+right]=dict(auc_difference=metrics[left]["AUC"]["mean"]-metrics[right]["AUC"]["mean"],
                                    percentile_ci95=np.quantile(boot[left]-boot[right],[.025,.975]).tolist())
    return dict(task=task,people=len(rows),folds=5,mode="R",region_width=1024,
                means_and_sd=metrics,paired_auc=paired,bootstrap_draws=2000,bootstrap_seed=11)


def main():
    os.umask(0o077)
    ops=ROOT/"ops"
    h.check(sha(REF/"manifest.json")==MANIFEST,"Unexpected official development manifest")
    with (ops/"readout.lock").open("a") as lock, threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for task in ("ucla","adhd","asd"):
            receipt=h.read(ops/(task+"-features-done.json"))
            h.check(receipt["checkpoint_sha256"]==CHECKPOINT and receipt["manifest_sha256"]==MANIFEST
                    and receipt["maps_fingerprint"],"Unbound extraction")
            manifest,rows=h.roster(REF,task,False)
            h.check(len(rows)=={"ucla":171,"adhd":416,"asd":757}[task],"Missing development people")
            # Verify original 116 feature bytes as well as the saved 116 fold predictions in compare().
            _,_,_,bank=h.source_bank(REF,rows)
            h.check(bank==BANKS[task],"Original 116 bank failed source replay")
            del _
            for k in (45,228): score_target(task,k,rows,receipt)
            h.write(ops/(task+"-readout.json"),compare(task,rows))
        h.write(ops/"readout-state.json",dict(state="complete",new_scores=6,replayed_116_scores=3))


if __name__=="__main__":
    try:
        main()
    except Exception as err:
        if not isinstance(err,BlockingIOError):
            h.write(ROOT/"ops/readout-state.json",dict(state="failed",error=repr(err)))
        raise
