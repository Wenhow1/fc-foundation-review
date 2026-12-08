"""Check fixed-threshold paired differences, bootstrap intervals and refit gaps."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import log_loss, roc_auc_score

METRICS=("AUC","ACC_05","SEN_05","SPE_05")
CLEAN_E20="2d8ef0abf954a911e7f314de8dfff6c64157f13d51f32cad47faddcd954a4981"
SOURCE="f73f8f6384b983f675f4538ef2e5182a7213cf9594e184bd06af1526a46d68d1"


def read(path):
    return json.loads(path.read_bytes())


def metrics(y,p):
    assert p.shape==y.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    z=p>=.5
    return np.array([roc_auc_score(y,p),np.mean(z==y),np.mean(z[y==1]),np.mean(~z[y==0])])


def resampled(y,p,sample,neg_counts,pos_counts):
    n,m=neg_counts.shape[1],pos_counts.shape[1]
    ranks=rankdata(p[sample],axis=1)
    auc=(ranks[:,n:].sum(1)-m*(m+1)/2)/(n*m)
    correct=(p[sample]>=.5)==y[sample]
    output=np.column_stack([auc,correct.mean(1),correct[:,n:].mean(1),correct[:,:n].mean(1)])
    # Independent count-weighted case/control AUC and all three operating characteristics.
    positive,negative=p[y==1],p[y==0]
    diff=positive[:,None]-negative
    pairs=(diff>0).astype(float)+.5*(diff==0)
    cmp_auc=np.sum((pos_counts@pairs)*neg_counts,axis=1)/(m*n)
    tp=pos_counts@(positive>=.5)
    tn=neg_counts@(negative<.5)
    np.testing.assert_allclose(output,np.column_stack([cmp_auc,(tp+tn)/(m+n),tp/m,tn/n]),rtol=0,atol=1e-12)
    return output


def compare(task,out):
    ref=out.parent.parent/"task6-dev20-full"
    if not (ref/"manifest.json").exists():
        raise FileNotFoundError(ref)
    assert read(ref/"feature-status"/(task+"-binding.json"))["checkpoint_sha256"]==CLEAN_E20
    canonical=read(ref/"manifest.json")["tasks"][task]
    banks=[read((r/"region-width-check"/task/"done.json")) for r in (ref,out)]
    assert all(b["n"]==len(canonical) and b["dim"]==1024 and b["folds"]==5 for b in banks)
    assert banks[0]["bank_sha256"]==read(ref/"results"/task/"done.json")["bank_sha256"]
    assert banks[1]["bank_sha256"]==read(out/"binding.json")["feature_banks"][task]
    stats={"clean":[],"candidate":[]}
    distributions={k:np.zeros((2000,4)) for k in stats}
    gaps={k:[] for k in stats}
    rng=np.random.default_rng(11)
    audit=[]
    for fold in range(5):
        expected=[r for r in canonical if r["fold"]==fold]
        y=np.array([r["y"] for r in expected])
        neg,pos=np.flatnonzero(y==0),np.flatnonzero(y==1)
        n,m=len(neg),len(pos)
        nd,pd=rng.choice(n,(2000,n)),rng.choice(m,(2000,m))
        sample=np.c_[neg[nd],pos[pd]]
        nc=np.stack([np.bincount(a,minlength=n) for a in nd])
        pc=np.stack([np.bincount(a,minlength=m) for a in pd])
        for model,folder,receipt in zip(stats,(ref,out),banks):
            f=read(folder/"region-width-check"/task/f"fold{fold}.private.json")
            assert f["source"]==SOURCE and f["bank"]==receipt["bank_sha256"] and f["fusion"]=="R" and f["seed"]==11
            assert f["ids"]==[r["key"] for r in expected] and f["y"]==y.tolist()
            p=np.array(f["prob"])
            point=metrics(y,p)
            np.testing.assert_allclose(point,[f["summary"][k] for k in METRICS],rtol=0,atol=1e-12)
            assert abs(log_loss(y,p)-f["summary"]["loss"])<1e-12
            stats[model].append(point)
            distributions[model]+=resampled(y,p,sample,nc,pc)/5
            end=[r for r in f["curves"] if r["split"]==3]
            assert len(end)==1 and end[0]["C"]==f["summary"]["C"] and end[0]["fit"]["n"]==len(canonical)-len(expected)
            gaps[model].append([end[0]["fit"]["AUC"],end[0]["assessed"]["AUC"],
                                end[0]["fit"]["loss"],end[0]["assessed"]["loss"]])
            assert abs(gaps[model][-1][1]-point[0])<1e-12
            audit.append(dict(fold=fold,model=model,people=int(len(y)),cases=int(m),selected_C=end[0]["C"],
                              refit_steps=end[0]["solver_steps"]))
    means={}
    for model,folds in stats.items():
        values=np.stack(folds)
        g=np.asarray(gaps[model]).mean(0)
        means[model]=dict(scores={k:dict(mean=float(values[:,i].mean()),fold_sd=float(values[:,i].std(ddof=1)))
                                  for i,k in enumerate(METRICS)},
                          outer_refit_train_AUC=g[0],outer_test_AUC=g[1],outer_refit_train_loss=g[2],outer_test_loss=g[3])
    deltas=np.asarray(stats["candidate"])-np.asarray(stats["clean"])
    boot=distributions["candidate"]-distributions["clean"]
    diff={k:dict(mean=float(deltas[:,i].mean()),ci95=np.quantile(boot[:,i],[.025,.975]).tolist())
          for i,k in enumerate(METRICS)}
    return dict(task=task,people=len(canonical),regions=116,region_width=1024,features=118784,
                models=means,candidate_minus_clean=diff,folds=5,reps=2000,seed=11,fold_level_training=audit,
                candidate_binding=read(out/"binding.json"),clean_sha256=CLEAN_E20)
