"""One CPU entry point for the V4 caches or a new checkpoint from tasks 38/39."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from experiment import ROOT,FC,OUT,GROUPS,HASHES,SCANS,read,dump,digest
from report_extra import report
from smoke import main as smoke

HERE=Path(__file__).resolve().parent

def run_group(root,g,arm):
    with (root/"logs"/f"{g}-{arm}.log").open("a") as log:
        for _ in range(2):
            p=subprocess.run([sys.executable,"-u",str(HERE/"worker.py"),str(root),g,arm],stdout=log,stderr=log)
            if not p.returncode:
                return
    raise RuntimeError(f"{g}/{arm} failed; see cell log")

def main(args):
    root=args.root.resolve()
    root.mkdir(exist_ok=True,parents=True)
    for d in ("logs","private","reports"):
        (root/d).mkdir(exist_ok=True)
    lock=(root/"supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.getpriority(os.PRIO_PROCESS,0)>0
    arms={"raw":{"sha256":"raw"}}
    if args.checkpoint:
        for i,path in enumerate(args.checkpoint,1):
            arms[f"ckpt{i}"]=dict(checkpoint=str(path.resolve()),sha256=digest(path),factory=args.factory)
    else:
        for s,h in HASHES.items():
            arms[str(s)]=dict(cached=s,sha256=h)
    cfg=dict(arms=arms,scans=SCANS)
    cfg_path=root/"config.json"
    if cfg_path.exists():
        assert read(cfg_path)==cfg,"Use a separate run directory for different inputs"
    dump(cfg_path,cfg)
    state=root/"reports/status.json";done=[];errors=[]
    def status(phase):
        dump(state,dict(state=phase,updated=time.time(),completed=done,errors=errors,total=len(GROUPS)*len(arms)))
    status("waiting_for_first_main")
    try:
        published=ROOT/"supplement/first_main.json"
        while not published.exists():
            time.sleep(30)
        receipt=read(published)
        assert re.fullmatch("[0-9a-f]{40}",receipt["commit"]) and receipt["verification_sha256"]==digest(OUT/"verification.json")
        assert read(OUT/"status.json")["state"]=="complete"
        status("smoke")
        dump(root/"reports/smoke.json",smoke(arms["ckpt1"] if args.checkpoint else None))
        status("running")
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs={pool.submit(run_group,root,g,a):f"{g}/{a}" for a in arms for g in GROUPS}
            for job in as_completed(jobs):
                try:
                    job.result();done.append(jobs[job])
                except Exception as exc:
                    errors.append(str(exc))
                status("running")
        if errors:
            raise RuntimeError("Cells failed")
        status("reporting")
        report(root)
        status("complete")
    except Exception as exc:
        errors.append(repr(exc));status("failed");raise

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"supplement")
    p.add_argument("--checkpoint",action="append",type=Path,help="Repeat for multiple seeds; use a new --root")
    p.add_argument("--factory",help="Optional module:function taking a checkpoint Path and returning a frozen node encoder")
    args=p.parse_args()
    if args.factory and not args.checkpoint:
        p.error("--factory requires --checkpoint")
    main(args)
