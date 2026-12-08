"""Conditional AUROC and paired person-bootstrap intervals over repeated predictions."""
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from experiment import BANK,OUT,TASKS,MODELS,RATIOS,institution
from common import PRIVATE,read,dump

def write(name,rows):
    path=OUT/name
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def auc_draws(y,predictions):
    p=np.atleast_2d(predictions)
    assert p.shape[1]==len(y) and np.isfinite(p).all()
    auc=np.array([roc_auc_score(y,row) for row in p])
    ranks=[np.unique(row,return_inverse=True)[1] for row in p]
    if np.all(p==p[0]):
        ranks=ranks[:1]
    rng=np.random.default_rng(34)
    draws=[]
    for _ in range(2000):
        count=np.bincount(rng.integers(len(y),size=len(y)),minlength=len(y))
        a=count*y;b=count-a
        denom=a.sum()*b.sum()
        if denom==0:
            continue
        scores=[]
        for r in ranks:
            pos=np.bincount(r,weights=a);neg=np.bincount(r,weights=b)
            scores.append(pos@(np.cumsum(neg)-.5*neg)/denom)
        draws.append(np.mean(scores))
    return auc,np.array(draws)

def collect(task,setting,y,banks,main,paired):
    res={}
    for m in MODELS:
        vals,bootstrap=auc_draws(y,banks[m])
        point=vals.mean()
        lo,hi=np.quantile(bootstrap,[.025,.975])
        basic=dict(task=task,setting=setting,n=len(y),cases=int(y.sum()),controls=int(len(y)-y.sum()))
        main.append(dict(basic,model=m,AUROC=point,low=lo,high=hi,valid=len(bootstrap),
                         repeat_AUROCs=",".join(format(v,".12g") for v in vals)))
        res[m]=point,bootstrap
    a,s=res["V4_S2"]
    for ref in ("raw_fc","C5"):
        b,t=res[ref]
        lo,hi=np.quantile(s-t,[.025,.975])
        paired.append(dict(basic,contrast="V4_S2 minus "+ref,delta=a-b,low=lo,high=hi,valid=len(t)))

def publish():
    OUT.mkdir(parents=True,exist_ok=True)
    few,delta,loso,ldelta,excluded=[],[],[],[],[]
    for t in TASKS:
        rows=read(PRIVATE/(t+".json"));y=np.array([r["y"] for r in rows])
        for pct in RATIOS:
            data={}
            for m in MODELS:
                with np.load(BANK/t/m/f"oof_{pct}.npz") as z:
                    data[m]=z["p"]
                assert data[m].shape==(5,len(y))
            collect(t,pct,y,data,few,delta)
        if t=="asd":
            site=np.asarray([institution(r["site"]) for r in rows])
            total={m:[] for m in MODELS};targets=[]
            for s in sorted(set(site)):
                te=np.flatnonzero(site==s);labels=y[te];counts=np.bincount(labels,minlength=2)
                if len(te)<20 or min(counts)<5:
                    excluded.append(dict(site=s,n=len(te),cases=int(counts[1]),controls=int(counts[0]),use="training only"))
                    continue
                banks={}
                for m in MODELS:
                    with np.load(BANK/t/m/f"site_{s}.npz") as z:
                        np.testing.assert_array_equal(z["te"],te)
                        assert not np.any(site[z["tr"]]==s)
                        banks[m]=z["p"]
                    total[m].append(banks[m])
                targets.extend(labels)
                collect(t,s,labels,banks,loso,ldelta)
            collect(t,"overall",np.asarray(targets),{m:np.concatenate(z) for m,z in total.items()},loso,ldelta)
    write("fewshot.tsv",few);write("fewshot_paired.tsv",delta)
    write("loso.tsv",loso);write("loso_paired.tsv",ldelta);write("small_sites.tsv",excluded)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True,layout="constrained")
    for ax,t in zip(axes,TASKS):
        for m in MODELS:
            r=[v for v in few if v["task"]==t and v["model"]==m]
            ax.plot(RATIOS,[v["AUROC"] for v in r],"o-",label=m)
        ax.set(title={"asd":"ABIDE-I","adhd":"ADHD-200 (non-NYU)","sz_pooled":"COBRE + SZ_UCLA"}[t],
               xlabel="Outer training sample (%)",xticks=RATIOS)
        ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("Mean out-of-fold AUROC")
    axes[-1].legend(fontsize=8)
    fig.savefig(OUT/"fewshot.png",dpi=180)
    plt.close(fig)
    dump(OUT/"verification.json",dict(fewshot_rows=len(few),paired_fewshot=len(delta),loso_rows=len(loso),
         paired_loso=len(ldelta),draws=2000,sites_held=len(loso)//5-1,sites_training_only=len(excluded)))
if __name__=="__main__":
    publish()
