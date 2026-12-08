"""Verify private OOF predictions and export only aggregate tables and provenance."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch_geometric

from cohorts import digest
from full_cpu import BASE, PUBLIC, SEEDS, TASKS, WORK

METHODS = ("raw_linear", "raw_krr", *(f"probe_s{s}" for s in SEEDS))


def independent_intervals(y, p):
    """Rank the actually resampled scores, not the precomputed subject weights."""
    rng = np.random.default_rng(24)
    chunks = []
    decision = p.argmax(1)
    for start in range(0, 2000, 64):
        size = min(64, 2000-start)
        draw = rng.integers(len(y), size=(size, len(y)))
        positive = y[draw]==1
        n1 = positive.sum(1)
        valid = (n1>0) & (n1<len(y))
        if not valid.any():
            continue
        positive, draw, n1 = positive[valid], draw[valid], n1[valid]
        n0 = len(y)-n1
        auc = []
        for cls, mask, n in [(1,positive,n1),(0,~positive,n0)]:
            ranks = rankdata(p[draw,cls], axis=1)
            auc.append(((ranks*mask).sum(1)-n*(n+1)/2)/(n1*n0))
        correct = decision[draw]==y[draw]
        ba = ((correct & positive).sum(1)/n1+(correct & ~positive).sum(1)/n0)/2
        chunks.append(np.column_stack(((auc[0]+auc[1])/2, ba)))
    samples = np.concatenate(chunks)
    return np.quantile(samples,[.025,.975],axis=0), len(samples)


def verify_scores(y,p,row):
    point = [np.mean([roc_auc_score(y==c,p[:,c]) for c in [0,1]]),
             balanced_accuracy_score(y,p.argmax(1))]
    ci,valid = independent_intervals(y,p)
    for i,name in enumerate(("AUROC","balanced_accuracy")):
        record = row["metrics"][name]
        np.testing.assert_allclose([record["estimate"],record["low"],record["high"]],
                                   [point[i],ci[0,i],ci[1,i]],atol=1e-12,rtol=0)
        assert record["valid"]==valid


def write_tsv(path,records):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0],delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def publish(source, dest):
    frozen=json.loads((PUBLIC/"freeze.json").read_text())
    freeze_hash=digest(PUBLIC/"freeze.json")
    checkpoint={str(s):digest(BASE/f"task18_preflight_673aac7/runs/s{s}/epoch_020.pt") for s in SEEDS}
    assert len(set(checkpoint.values()))==3
    folds_table, oof, sanity=[],[],{}
    people={}
    for task in TASKS:
        spec=frozen[task]
        label_path=WORK/"private"/(task+".json")
        assert digest(label_path)==spec["roster_sha256"]
        rows=json.loads(label_path.read_text())
        keys=[r["key"] for r in rows]
        lookup={key:i for i,key in enumerate(keys)}
        assert len(lookup)==len(keys)==spec["matched"]
        y=np.array([r["y"] for r in rows])
        parts=[]
        for k in range(5):
            f=PUBLIC/task/f"fold{k}.txt"
            assert digest(f)==spec["files"][f.name]
            parts.append([lookup[key] for key in f.read_text().splitlines()])
        order=np.concatenate(parts)
        assert np.array_equal(np.sort(order),np.arange(len(y)))
        people[task]=set(keys)
        group="sz_pooled" if task.startswith("sz_") else task
        for column in METHODS:
            probe=column.startswith("probe")
            model=column.removeprefix("probe_s") if probe else "raw"
            method="probe" if probe else column
            folder=source/f"{group}_{model}"
            job=json.loads((folder/"results.json").read_text())
            assert (job["group"],job["model"],job["device"])==(group,model,"cpu")
            assert job["nice"]>0 and job["freeze_sha256"]==freeze_hash
            assert job["checkpoint_sha256"]==checkpoint.get(model)
            with np.load(folder/f"{task}_{method}.private.npz",allow_pickle=False) as data:
                assert data["keys"].tolist()==keys
                np.testing.assert_array_equal(data["y"],y)
                for k,ix in enumerate(parts):
                    np.testing.assert_array_equal(data["fold"][ix],k)
                p=data["p"]
            assert p.shape==(len(y),2) and np.isfinite(p).all()
            summaries=job["results"][f"{task}/{method}"]
            assert [r["fold"] for r in summaries]==[0,1,2,3,4,"OOF"]
            for row,ix in zip(summaries,[*parts,order]):
                assert row["n"]==len(ix)
                verify_scores(y[ix],p[ix],row)
                result=dict(task=task,atlas=spec["atlas"],method=column,fold=row["fold"],n=len(ix),
                            cases=int(y[ix].sum()),controls=int((y[ix]==0).sum()))
                for name,stats in row["metrics"].items():
                    for key,value in stats.items():
                        result[name if key=="estimate" else name+"_"+key]=value
                if row["fold"]=="OOF":
                    oof.append(result)
                else:
                    folds_table.append(dict(result,regularization=row["regularization"]))
            if task=="asd" and column in ("raw_linear","raw_krr","probe_s11"):
                ref=WORK/f"private/release_fold0/{method}_0.private.npz"
                with np.load(ref,allow_pickle=False) as old:
                    assert old["keys"].tolist()==[keys[i] for i in parts[0]]
                    diff=np.abs(old["p"]-p[parts[0]]).max()
                    np.testing.assert_allclose(old["p"],p[parts[0]],rtol=0,atol=1e-10)
                sanity[column]=float(diff)
            print(task,column,"verified",flush=True)
    assert people["sz_cobre"].isdisjoint(people["sz_ucla"])
    assert people["sz_pooled"]==people["sz_cobre"]|people["sz_ucla"]
    assert (len(oof),len(folds_table))==(25,125)
    dest.mkdir(parents=True,exist_ok=True)
    write_tsv(dest/"oof.tsv",oof)
    write_tsv(dest/"folds.tsv",folds_table)
    source_dir=Path(__file__).resolve().parent
    receipt=dict(checkpoint_sha256=checkpoint,freeze_sha256=freeze_hash,
                 code_sha256={p:digest(source_dir/p) for p in ("cohorts.py","inputs.py","statistics24.py","full_cpu.py","full_cpu_report.py")},
                 verified_oof_rows=25,verified_outer_fits=125,verified_metric_estimates=300,
                 independently_verified_intervals=300,bootstrap_draws=2000,
                 previous_abide_fold0_max_abs_score_difference=sanity,
                 torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
                 scipy=scipy.__version__,pyg=torch_geometric.__version__,device="cpu")
    (dest/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    publish(a.source,a.output)
