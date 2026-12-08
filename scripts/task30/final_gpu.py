"""Queue-owned single GPU process. Resume only the requested fits and refresh complete tables."""
import argparse
import csv
import fcntl
import os
import time
from common import RUN,OUTPUT,PRIVATE,REPO,TASKS,name,read,dump
from budget import Lease,BudgetStop
from report import refresh
from worker import evaluate

def work(stage):
    lock=(RUN/f"final_{stage}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=OUTPUT/f"final_{stage}.json"
    completed=RUN/f"final_{stage}.done.json"
    if stage=="s2":
        assert (RUN/"final_fill.done.json").is_file()
        units=[(3,t,m) for m in ("probe","warmft") for t in TASKS]
    else:
        p=REPO/"reports/downstream_gpu_v1/rounds12/pending.tsv"
        with p.open() as f:
            rows=list(csv.DictReader(f,delimiter="\t"))
        assert sum(len(r["folds_missing"].split(",")) for r in rows)==35
        units=[(int(r["round"]),r["task"],r["method"]) for r in rows]
    def status(state):
        folds={name(t,m,11,r):len(list((PRIVATE/"fits"/name(t,m,11,r)).glob("fold*.npz"))) for r,t,m in units}
        dump(path,dict(state=state,updated=time.time(),folds=folds,budget_hours=8 if stage=="fill" else 6))
    try:
        with Lease("t30-final-"+stage,4 if stage=="fill" else 5):
            for r,t,m in units:
                status("running "+name(t,m,11,r))
                evaluate(t,m,11,r,"cuda")
                refresh()
            status("complete")
            dump(completed,dict(completed=time.time(),tables=str(OUTPUT)))
    except BudgetStop:
        refresh()
        status("budget_exhausted")
    except Exception as exc:
        status("failed: "+repr(exc))
        raise

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["fill","s2"])
    work(p.parse_args().stage)
