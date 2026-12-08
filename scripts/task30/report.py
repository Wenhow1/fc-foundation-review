"""Align predictions by frozen IDs; use identical person draws for every contrast."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from common import *
from cohorts import digest

def score(y,p,draw):
    labels=y[draw]
    pos=labels==1
    n1=pos.sum(1)
    n0=labels.shape[1]-n1
    ok=n0*n1>0
    # Only valid draws enter either method in a paired comparison.
    draw,pos,n1,n0=draw[ok],pos[ok],n1[ok],n0[ok]
    auc=[]
    for c,mask,n in [(1,pos,n1),(0,~pos,n0)]:
        ranks=rankdata(p[draw,c],axis=1)
        auc.append(((mask*ranks).sum(1)-n*(n+1)/2)/(n0*n1))
    hit=p.argmax(1)[draw]==y[draw]
    return np.column_stack(((auc[0]+auc[1])/2,((hit&pos).sum(1)/n1+(hit&~pos).sum(1)/n0)/2))

def distribution(y,p):
    point=score(y,p,np.arange(len(y))[None,:])[0]
    rng=np.random.default_rng(24)
    samples=[score(y,p,rng.integers(len(y),size=(min(64,2000-j),len(y)))) for j in range(0,2000,64)]
    return point,np.concatenate(samples)

def table(path,rows):
    if not rows:
        return
    temp=path.with_suffix(".tmp")
    with temp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)

def row(task,model,point,samples):
    v=dict(task=task,method=model,valid_draws=len(samples))
    for i,k in enumerate(("AUROC","balanced_accuracy")):
        lo,hi=np.quantile(samples[:,i],[.025,.975])
        v.update({k:point[i],k+"_low":lo,k+"_high":hi})
    return v

def refresh():
    ref=read(OUTPUT/"preflight.json")
    assert digest(PUBLIC/"freeze.json")==ref["freeze"]
    raw_file=REPO/"reports/downstream_cpu_full/oof.tsv"
    assert digest(raw_file)==ref["cpu_oof"]
    with raw_file.open() as f:
        cpu=[r for r in csv.DictReader(f,delimiter="\t") if r["method"].startswith("raw_")]
    summaries=[]
    comparisons=[]
    for task in TASKS:
        ids=[]
        spec=read(PUBLIC/"freeze.json")[task]
        for k in range(5):
            path=PUBLIC/task/f"fold{k}.txt"
            assert digest(path)==spec["files"][path.name]
            ids.append(path.read_text().splitlines())
        key=sum(ids,[])
        lr=PRIVATE/f"{task}_raw_linear.private.npz"
        assert digest(lr)==ref["tasks"][task]["cpu_lr_sha256"]
        with np.load(lr,allow_pickle=False) as z:
            ix={v:i for i,v in enumerate(z["keys"].tolist())}
            order=[ix[v] for v in key]
            y=z["y"][order]
            p=z["p"][order]
        cache=PRIVATE/"bootstrap"
        cache.mkdir(exist_ok=True)
        def calc(tag,values):
            path=cache/f"{task}_{tag}.npz"
            import hashlib
            signature=hashlib.sha256(values.tobytes()+y.tobytes()).hexdigest()
            if path.exists():
                with np.load(path,allow_pickle=False) as z:
                    if str(z["signature"])==signature:
                        return z["point"],z["samples"]
            point,samples=distribution(y,values)
            temp=path.with_suffix(".tmp.npz")
            np.savez(temp,signature=signature,point=point,samples=samples)
            temp.replace(path)
            return point,samples
        scores={"raw_linear":calc("raw_linear",p)}
        for r in cpu:
            if r["task"]==task:
                v=dict(task=task,method=r["method"],valid_draws=int(r["AUROC_valid"]))
                for m in ("AUROC","balanced_accuracy"):
                    for s in ("","_low","_high"):
                        v[m+s]=float(r[m+s])
                summaries.append(v)
        for rd in (1,2,3):
            for method in (*MODELS,"warmft",*(m+"fix" for m in BASELINES)):
                if method.endswith("fix") and not (RUN/"repair/diagnosis/cleared.json").exists():
                    continue
                if method in BASELINES:
                    continue  # Historical baseline predictions are quarantined.
                for seed in (11,12,13):
                    job=name(task,method,seed,rd)
                    d=PRIVATE/"fits"/job
                    if not all((d/f"fold{k}.npz").exists() for k in range(5)):
                        continue
                    preds=[]
                    off=0
                    for k in range(5):
                        with np.load(d/f"fold{k}.npz",allow_pickle=False) as z:
                            assert z["keys"].tolist()==ids[k] and z["y"].tolist()==y[off:off+len(ids[k])].tolist()
                            preds.append(z["p"])
                        off+=len(ids[k])
                    tag=f"r{rd}_{method}_s{seed}"
                    scores[tag]=calc(tag,np.concatenate(preds))
                    summaries.append(row(task,tag,*scores[tag]))
        for tag,(point,samples) in scores.items():
            if "finetune" in tag or "warmft" in tag:
                rd,_,s=tag.split("_")
                refs=["raw_linear","r1_scratch_s11",f"{rd}_probe_{s}"]
                if "warmft" in tag:
                    refs.append(f"{rd}_finetune_{s}")
            else:
                refs=[]
            if tag.startswith("r2_"):
                refs.append(tag.replace("r2_","r1_",1))
            if tag.startswith("r3_"):
                refs.append(tag.replace("r3_","r2_",1))
                refs.append(tag.replace("r3_","r1_",1))
            for other in refs:
                if other in scores:
                    q,b=scores[other]
                    comparisons.append(row(task,tag+" minus "+other,point-q,samples-b))
    table(OUTPUT/"oof.tsv",summaries)
    table(OUTPUT/"paired.tsv",comparisons)
