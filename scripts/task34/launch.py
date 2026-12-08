"""Resume independent CPU cells, then validate and publish the full curves."""
import fcntl
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from experiment import ROOT,BANK,OUT,TASKS,MODELS
from common import dump
from summarize import publish

def execute(t,m):
    d=BANK/t/m
    if (d/"done.json").exists():
        return
    with (ROOT/"logs"/f"{t}-{m}.log").open("a") as f:
        subprocess.run([sys.executable,"-u",str(__file__).replace("launch.py","experiment.py"),t,m],stdout=f,stderr=f,check=True)

def main():
    (ROOT/"logs").mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/"supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time()
    failures=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(execute,t,m):f"{t}/{m}" for m in ("V4_S2","raw_fc","C5","V4","C0") for t in TASKS}
        dump(OUT/"status.json",dict(state="running",started=started,total=len(jobs),finished=0))
        for n,job in enumerate(as_completed(jobs),1):
            try:
                job.result()
            except Exception as exc:
                failures.append(dict(cell=jobs[job],error=repr(exc)))
            dump(OUT/"status.json",dict(state="running",started=started,total=len(jobs),finished=n-len(failures),failures=failures))
    if not failures:
        publish()
    dump(OUT/"status.json",dict(state="failed" if failures else "complete",failures=failures,finished=15-len(failures),seconds=time.time()-started))
if __name__=="__main__":
    main()
