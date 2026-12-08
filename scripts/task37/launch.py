import fcntl
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from experiment import ROOT,OUT,GROUPS,MODELS,freeze,read,dump
from summary37 import publish

def work(g,arm):
    with (ROOT/"logs"/f"{g}-{arm}.log").open("a") as f:
        for attempt in range(2):
            p=subprocess.run([sys.executable,"-u",str(ROOT/"code/experiment.py"),g,arm],stdout=f,stderr=f)
            if p.returncode==0:
                return
        raise RuntimeError(f"{g}/{arm}: exit {p.returncode}")

def main():
    lock=(ROOT/"supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(OUT/"smoke.json")["device"]=="cpu"
    freeze()
    start=time.time()
    done=[];failed=[]
    def status(state):
        dump(OUT/"status.json",dict(state=state,started=start,updated=time.time(),total=12,completed=done,errors=failed))
    status("running")
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            jobs={pool.submit(work,g,arm):f"{g}/{arm}" for arm in MODELS for g in GROUPS}
            for job in as_completed(jobs):
                try:
                    job.result()
                    done.append(jobs[job])
                except Exception as exc:
                    failed.append(str(exc))
                status("running")
        if failed:
            raise RuntimeError("See cell logs")
        status("paired_bootstrap")
        publish()
        status("complete")
    except Exception as exc:
        failed.append(repr(exc))
        status("failed")
        raise

if __name__=="__main__":
    main()
