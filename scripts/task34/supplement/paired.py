"""Build the aggregate contrast table directly from aligned five-fold OOF probabilities."""
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from probes import BANK,OUT,TASKS,HASHES
from common import RUN,PRIVATE,PUBLIC,read,dump
from cohorts import digest
from report import distribution,table

def aligned(task,arm,ids,y):
    if arm=="FC":
        path=PRIVATE/f"{task}_raw_linear.private.npz"
        assert digest(path)==read(RUN/"reports/downstream_gpu_v1/preflight.json")["tasks"][task]["cpu_lr_sha256"]
        with np.load(path,allow_pickle=False) as z:
            lookup={k:i for i,k in enumerate(z["keys"].tolist())}
            ordered=sum(ids,[])
            assert len(lookup)==len(z["keys"])==len(ordered)
            ix=[lookup[k] for k in ordered]
            np.testing.assert_array_equal(z["y"][ix],y)
            np.testing.assert_array_equal(z["fold"][ix],np.concatenate([np.full(len(part),k) for k,part in enumerate(ids)]))
            p=z["p"][ix]
    else:
        if arm=="V4_11":
            folder=PRIVATE/"fits"/f"t30-r2-{task}-probe-s11"
        elif arm.startswith("C5_"):
            folder=PRIVATE/"fits"/f"t30-r1-{task}-probe-s{arm.split('_')[1]}"
        else:
            folder=BANK/task/arm
            assert read(folder/"fit.json")["checkpoint"]==HASHES[arm]
        scores=[]
        labels=[]
        for k,part in enumerate(ids):
            with np.load(folder/f"fold{k}.npz",allow_pickle=False) as z:
                assert z["keys"].tolist()==part
                scores.append(z["p"]);labels.extend(z["y"].tolist())
        np.testing.assert_array_equal(labels,y)
        p=np.concatenate(scores)
    assert p.shape==(len(y),2) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    np.testing.assert_allclose(p.sum(1),1,atol=1e-7,rtol=0)
    return p

def contrasts(partial):
    if partial:
        return [("V4_11","FC"),("V4_11","C5_11")]
    return [(f"V4_{s}","FC") for s in (11,12,13)]+[("V4_mean","FC")]+[(f"V4_{s}",f"C5_{s}") for s in (11,12,13)]+[("V4_11","V4_11_random")]

def report(partial=False):
    pairs=contrasts(partial)
    records=[]
    checks={}
    freeze=read(PUBLIC/"freeze.json")
    assert digest(PUBLIC/"freeze.json")==read(RUN/"reports/downstream_gpu_v1/preflight.json")["freeze"]
    for task in TASKS:
        spec=freeze[task]
        roster=PRIVATE/f"{task}.json"
        assert digest(roster)==spec["roster_sha256"]
        byid={r["key"]:r for r in read(roster)}
        ids=[]
        for k in range(5):
            f=PUBLIC/task/f"fold{k}.txt"
            assert digest(f)==spec["files"][f.name]
            ids.append(f.read_text().splitlines())
        ordered=sum(ids,[])
        assert len(ordered)==len(set(ordered))==len(byid) and set(ordered)==set(byid)
        y=np.array([byid[key]["y"] for key in ordered])
        needed={m for pair in pairs for m in pair}
        probs={m:aligned(task,m,ids,y) for m in sorted(needed-{"V4_mean"})}
        if "V4_mean" in needed:
            probs["V4_mean"]=np.mean([probs[f"V4_{s}"] for s in (11,12,13)],axis=0)
        stats={m:distribution(y,p) for m,p in probs.items()}  # identical PCG64(24) person draws
        for m,(point,samples) in stats.items():
            ref=[roc_auc_score(y,probs[m][:,1]),balanced_accuracy_score(y,probs[m].argmax(1))]
            np.testing.assert_allclose(ref,point,rtol=0,atol=1e-10)
        for a,b in pairs:
            v,w=stats[a];q,z=stats[b]
            lo,hi=np.quantile(w-z,[.025,.975],axis=0)
            record=dict(task=task,n=len(y),cases=int(y.sum()),atlas=spec["atlas"],pretrain_train=spec["pretraining"]["train"],
                        pretrain_validation=spec["pretraining"]["validation"],pretraining_exposure="unlabeled",model=a,reference=b,valid_draws=len(w))
            for j,metric in enumerate(("AUROC","balanced_accuracy")):
                record.update({metric:v[j],metric+"_ref":q[j],metric+"_delta":v[j]-q[j],
                               metric+"_low":lo[j],metric+"_high":hi[j]})
            records.append(record)
        checks[task]=dict(people=len(y),classes=np.bincount(y).tolist(),fold_sizes=list(map(len,ids)))
    assert len(records)==(10 if partial else 40)
    dest=OUT/("initial.tsv" if partial else "paired.tsv")
    table(dest,records)
    dump(OUT/("initial_receipt.json" if partial else "verification.json"),dict(freeze_sha256=digest(PUBLIC/"freeze.json"),rows=len(records),
         tasks=checks,checkpoint_sha256=HASHES,table_sha256=digest(dest),bootstrap_draws=2000,bootstrap_seed=24,
         ensemble="mean of three two-class OOF probability vectors for each person",methods=sorted(needed)))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    report(parser.parse_args().partial)
