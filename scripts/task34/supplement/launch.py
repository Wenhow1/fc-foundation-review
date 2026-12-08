import fcntl
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from probes import ROOT,OUT,HASHES,dump
from common import REPO
from pathlib import Path

def run(group,arm):
    with (ROOT/"logs"/f"{group}-{arm}.log").open("a") as log:
        for _ in range(2):
            rc=subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("probes.py")),group,arm],stdout=log,stderr=log).returncode
            if rc==0:
                return
        raise RuntimeError(f"{group} {arm} exit {rc}")

def main():
    (ROOT/"logs").mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/"supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time()
    failed=[]
    with ThreadPoolExecutor(max_workers=9) as pool:
        jobs=[pool.submit(run,group,arm) for group in ("asd","adhd","sz_pooled") for arm in HASHES]
        dump(OUT/"status.json",dict(state="extracting_and_fitting",started=started,completed=0))
        for n,job in enumerate(as_completed(jobs),1):
            try:job.result()
            except Exception as exc:failed.append(repr(exc))
            dump(OUT/"status.json",dict(state="extracting_and_fitting",started=started,completed=n-len(failed),errors=failed))
    try:
        if failed:raise RuntimeError(str(failed))
        from paired import report
        report(partial=False)
        dump(OUT/"status.json",dict(state="complete",started=started,seconds=time.time()-started))
    except Exception as exc:
        dump(OUT/"status.json",dict(state="failed",error=repr(exc)))
        raise
    finally:
        # Resume the previously failed C0 cells after this higher-priority batch.
        cmd=REPO/"scripts/task34/run.sh"
        with (ROOT.parent/"supervisor-resume.log").open("a") as log:
            subprocess.Popen(["bash",str(cmd),"launch"],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
if __name__=="__main__":
    main()
