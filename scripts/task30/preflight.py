"""Verify the existing AutoDL FC bytes and bind the previous CPU references."""
import csv
from collections import Counter
import numpy as np
from cohorts import digest
from full_cpu import bootstrap
from inputs import cohort
from common import *

ROOT = FC/"data/coordinate_v2_task17/revision-6ibr87eg"

def data(task):
    return cohort(ROOT,PRIVATE,PUBLIC,task)

def c5(seed):
    path=FC/f"runs/task22/C5_{seed}/epoch_020.pt"
    entry=read(REPO/"reports/scale_confirm_v1/school_backups.json")[f"C5_{seed}"][path.name]
    if path.stat().st_size!=entry["bytes"] or digest(path)!=entry["sha256"]:
        raise ValueError("C5 backup digest mismatch")
    return path

def run():
    tables=REPO/"reports/downstream_cpu_full"
    verification=read(tables/"verification.json")
    assert digest(PUBLIC/"freeze.json")==verification["freeze_sha256"]
    with (tables/"folds.tsv").open() as fp:
        counts={(r["task"],int(r["fold"])):int(r["n"]) for r in csv.DictReader(fp,delimiter="\t") if r["method"]=="raw_linear"}
    with (tables/"oof.tsv").open() as fp:
        ref={r["task"]:r for r in csv.DictReader(fp,delimiter="\t") if r["method"]=="raw_linear"}
    seen=set()
    tasks={}
    for task in TASKS:
        spec,rows,folds,views=data(task)
        keys=[r["key"] for r in rows]
        seen.update(keys)
        ix=np.concatenate(folds)
        fold=np.empty(len(rows),int)
        for k,part in enumerate(folds):
            assert len(part)==counts[task,k]
            fold[part]=k
        p=PRIVATE/f"{task}_raw_linear.private.npz"
        with np.load(p,allow_pickle=False) as bank:
            assert bank["keys"].tolist()==keys
            np.testing.assert_array_equal(bank["fold"],fold)
            np.testing.assert_array_equal(bank["y"],[r["y"] for r in rows])
            m=bootstrap(bank["y"][ix],bank["p"][ix])
        for metric,v in m.items():
            for field,suffix in [("estimate",""),("low","_low"),("high","_high")]:
                assert abs(v[field]-float(ref[task][metric+suffix]))<1e-12
        tasks[task]=dict(n=len(rows),folds=list(map(len,folds)),atlas=spec["atlas"],
                         pretrain=dict(Counter(r["pretrain"] for r in rows)),cpu_lr_sha256=digest(p))
        del views
    assert len(seen)==1758
    dump(OUTPUT/"preflight.json",dict(unique_people=len(seen),tasks=tasks,freeze=verification["freeze_sha256"],
         checkpoints={s:digest(c5(s)) for s in (11,12,13)},cpu_oof=digest(tables/"oof.tsv"),cpu_folds=digest(tables/"folds.tsv")))
if __name__=="__main__":
    run()
