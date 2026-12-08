"""Run the archived R-only full-width classifier on additional signed frozen banks."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
RUNS=ROOT.parent
REF=RUNS/"task6-dev20-full"
CODE=REF/"code"
sys.path.insert(0,str(CODE))
import dev20_h1 as h
import dev20_fullwidth as archive
from threadpoolctl import threadpool_limits

CLEAN="26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331"
ABCD="0c30b8e9be0ac868542a5fafdf3bee3804a3a0b46a8eea87191aef5b0ca00a9b"
MANIFEST="39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66"
DEV="4e7d293b74ef560607495973e5e2416a5368bd0621de6ece17936b6f41558e21"
ARCHIVE="f73f8f6384b983f675f4538ef2e5182a7213cf9594e184bd06af1526a46d68d1"
HELPER="15534145539507fa43235e4a03ade5ce7e8f83547f114122ed93e307c8f56e97"
SIZES={"ucla":(171,342),"adhd":(416,804),"asd":(757,1475)}
# tag: training root, folder cohort, arm, updates, fixed digest if already published, optional LR.
ARMS={
    "abcd-full":("task6","design-abcd","full",16020,"d9e30a8f69d4d86210c12d2d04aadba2fdd20abdd067064cbd385bf8c771af91",.00025),
    "abcd-budget4660":("task6-abcd-budget1203","design-abcd","full",4660,None,.00025),
    "base1e-4-2L":("task6-depth-lr1203","design-clean","full",4660,None,.0001),
    "base1e-4-4L":("task6-depth-lr1203","design-clean","full-4L",4660,None,.0001),
    "profile-mask-50":("task6-profile-mask50-1203","design-clean","profile-mask-50",4660,None,.00025),
}


def sha(path):
    hasher=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): hasher.update(chunk)
    return hasher.hexdigest()


def status(path,**fields):
    h.write(path,dict(updated_unix=time.time(),**fields))


def upstream(tag):
    source=RUNS/("task6-dev20-"+tag)
    p=source/"ops/status.json"
    if p.exists():
        state=h.read(p)["state"]
        if state in ("complete","failed","partial_failure"): return state
    tr,_,arm,*_=ARMS[tag]
    if tag=="abcd-budget4660": p=RUNS/tr/"ops/state.json"
    elif tag=="profile-mask-50": p=RUNS/tr/"ops/state.json"
    elif tag.startswith("base1e-4"): p=RUNS/tr/"ops"/arm/"state.json"
    else: return "waiting"
    if p.exists():
        s=h.read(p)
        if (s.get("stage") or s.get("phase")) in ("failed","stopped_at_400","admission_failed","queue_failed"):
            return "failed"
    return "waiting"


def verify(tag):
    source=RUNS/("task6-dev20-"+tag)
    tr,cohort,arm,steps,signed,base_lr=ARMS[tag]
    training=RUNS/tr/"train/design-region-v1"/cohort/(arm+"-b16-w0.1")
    done=h.read(training/"done.json"); cfg=done["config"]
    enc=sha(training/"epoch_020.pt")
    if signed: h.check(signed==enc,"Archived E20 digest changed")
    h.check(done["epoch"]==20 and done["updates"]==steps and cfg["cohort"]==cohort and cfg["arm"]==arm and
            cfg["split"]==(ABCD if cohort=="design-abcd" else CLEAN) and cfg["weight"]==.1 and cfg["batch"]==16
            and cfg["seed"]==11 and cfg.get("base_lr",.00025)==base_lr,"Unexpected E20 configuration")
    if tag=="abcd-budget4660":
        h.check(cfg["budget"]["people_presentations"]==74340 and h.read(source/"ops/status.json")["checkpoint_sha256"]==enc,
                "Equal-budget H1 checkpoint does not match completed 4,660-update run")
    h.check(sha(source/"manifest.json")==sha(REF/"manifest.json")==MANIFEST,"Nonmatching manifest")
    banks={}
    for task,(people,views) in SIZES.items():
        b=h.read(source/"feature-status"/(task+"-binding.json"))
        progress=h.read(source/"feature-status"/(task+"-progress.json"))
        r=h.read(source/"results"/task/"done.json")
        h.check(b["checkpoint_sha256"]==enc and b["config"]==cfg and b["development_sha256"]==DEV
                and r["development_sha256"]==DEV and r["manifest_sha256"]==MANIFEST and not r["smoke"] and
                (r["n_people"],r["n_views"],r["pca_dim"])==(people,views,64) and
                progress["people"]==progress["selected_people"]==people and
                progress["views_written"]+progress["views_reused"]==progress["selected_views"]==views,
                "Canonical H1 bank is incomplete or belongs to a different model")
        banks[task]=r["bank_sha256"]
    return source,dict(tag=tag,checkpoint_sha256=enc,manifest_sha256=MANIFEST,feature_banks=banks,
                       training_updates=steps,cohort=cohort,arm=arm,fullwidth_code=ARCHIVE,helper=HELPER,
                       fullwidth=1024,classification_width=118784,fusion="R",effective_threads=1)


def execute(tag, one_task=None):
    source,binding=verify(tag)
    out=ROOT/tag
    out.mkdir(exist_ok=True)
    for relative in ("manifest.json","features","coverage","results"):
        link=out/relative
        if not link.exists(): link.symlink_to(source/relative)
        h.check(link.resolve()==(source/relative).resolve(),"Invalid cached input link")
    receipt=out/"binding.json"
    if receipt.exists(): h.check(h.read(receipt)==binding,"Output already bound to another run")
    else: h.write(receipt,binding)
    archive.JOB=out
    # The code and all numeric options are identical to the archived Clean estimator.
    for task in ((one_task,) if one_task else SIZES):
        status(out/"status.json",state="fitting_cached_bank",task=task)
        archive.run(task)
        result=h.read(out/"region-width-check"/task/"done.json")
        h.check(result["dim"]==1024 and result["bank_sha256"]==binding["feature_banks"][task],"Wrong fitted bank")
    if one_task: return
    from fullwidth_compare import compare
    h.write(out/"aggregate.json",{task:compare(task,out) for task in SIZES})
    status(out/"status.json",state="complete",aggregate_sha256=sha(out/"aggregate.json"),upstream=binding)


def supervise():
    p=ROOT/"ops/status.json"
    for tag in ARMS:
        while upstream(tag)=="waiting":
            status(p,state="waiting_for_verified_canonical_H1",next_arm=tag,pid=os.getpid())
            time.sleep(60)
        if upstream(tag)!="complete":
            out=ROOT/tag; out.mkdir(exist_ok=True)
            status(out/"status.json",state="upstream_failed",tag=tag)
            continue
        try:
            with threadpool_limits(limits=1):
                execute(tag)
        except Exception as e:
            out=ROOT/tag; out.mkdir(exist_ok=True)
            status(out/"status.json",state="failed",error=repr(e))
            import traceback
            traceback.print_exc()
    outcome={tag:h.read(ROOT/tag/"status.json")["state"] for tag in ARMS}
    status(p,state="complete" if all(v=="complete" for v in outcome.values()) else "finished_with_failures",outcomes=outcome)


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--task", choices=SIZES)
    args=parser.parse_args()
    h.check(os.getenv("CUDA_VISIBLE_DEVICES")=="" and sha(Path(archive.__file__))==ARCHIVE and sha(Path(h.__file__))==HELPER,
            "Use the original CPU full-width release")
    (ROOT/"ops").mkdir(exist_ok=True)
    with (ROOT/"ops/lane.lock").open("a") as lock, threadpool_limits(limits=1):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.arm: execute(args.arm,args.task)
        else: supervise()
