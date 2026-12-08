"""Submit P2 specs to the task-29 queue and publish aggregates. Never launch GPU workers here."""
import fcntl
import math
import subprocess
import sys
import time
from datetime import datetime,timezone
from common import *
from report import refresh

Q=FC/"queue"
ENTRY=REPO/"scripts/task30/run.sh"

def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()

def submit(tag,reserve,args,requires=None):
    cmd=[sys.executable,str(Q/"submit.py"),"--id",tag,"--priority","P2","--reserve-mib",str(reserve),"--cwd",str(RUN)]
    if requires:
        cmd+=["--requires-file",str(requires)]
    cmd+=["--","/bin/bash",str(ENTRY),*args]
    subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)

def job_batch(rd,methods_seeds):
    pilot=read(OUTPUT/f"smoke_cuda_r{rd}.json")["measurements"]
    jobs=[]
    for method,seed in methods_seeds:
        for task in TASKS:
            tag=name(task,method,seed,rd)
            measured=pilot["asd" if task=="asd" else "sz_cobre"][method]
            reserve=measured["reserve_mib"]
            args=["worker",task,method,str(seed),str(rd)]
            requires=HANDOFF if rd==2 else None
            if not (Q/"jobs"/(tag+".json")).exists():
                submit(tag,reserve,args,requires)
            # Queue exit receipts are immutable. Requeue a transient failure once
            # under a new queue ID; the worker resumes the same logical fit.
            receipt=Q/"receipts"/(tag+".json")
            if receipt.exists() and read(receipt)["returncode"]!=0:
                log=Q/"logs"/(tag+".log")
                text=log.read_text(errors="replace")[-24000:] if log.exists() else ""
                rc=read(receipt)["returncode"]
                if rc in (-9,-15,137,143) or "out of memory" in text.lower():
                    retry=tag+"-retry1"
                    if not (Q/"jobs"/(retry+".json")).exists():
                        submit(retry,min(30000,max(reserve+1536,math.ceil(reserve*1.35))),args,requires)
            jobs.append(tag)
    return jobs

def summary(jobs):
    states={}
    for tag in jobs:
        actual=tag+"-retry1" if (Q/"jobs"/(tag+"-retry1.json")).exists() else tag
        finished=Q/"receipts"/(actual+".json")
        progress=RUN/"progress"/(tag+".json")
        if finished.exists():
            rc=read(finished)["returncode"]
            states[tag]=read(progress).get("state","incomplete") if rc==0 and progress.exists() else f"exit_{rc}"
        else:
            states[tag]="active" if (Q/"active"/(actual+".json")).exists() else "queued"
    return states

def pilot(rd):
    path=OUTPUT/f"smoke_cuda_r{rd}.json"
    tag=f"t30-r{rd}-pilot"
    if path.exists():
        return "passed"
    if not (Q/"jobs"/(tag+".json")).exists():
        submit(tag,10000,["smoke","cuda",str(rd)],HANDOFF if rd==2 else None)
    receipt=Q/"receipts"/(tag+".json")
    if receipt.exists():
        return f"pilot_failed_{read(receipt)['returncode']}"
    return "pilot_queued_or_active"

def estimate(pilot_data,planned):
    # Upper training exposure: two inner fits at up to six epochs plus outer refit.
    # Validation time (including inference) is conservatively costed at training throughput.
    counts=read(OUTPUT/"preflight.json")["tasks"]
    total=0.
    for method,seed in planned:
        for t in TASKS:
            n=counts[t]["n"]
            sec=pilot_data["asd" if t=="asd" else "sz_cobre"][method]["seconds_per_person"]
            people=n if method=="probe" else n*(5*.8*(2*6+6)+1)
            total+=people*sec
    return round(total/3600,2)

def main():
    lock=(RUN/"follow.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=OUTPUT/"status.json"
    initial=read(status)["started_unix"] if status.exists() else time.time()
    deadline=initial+72*3600
    required=[("probe",s) for s in (11,12,13)]+[(m,11) for m in MODELS if m!="probe"]
    last_signature=None
    while True:
        now=time.time()
        out=dict(started_unix=initial,updated_utc=utc(now),host=os.uname().nodename,queue_priority="P2",deadline_utc=utc(deadline))
        try:
            if not (Q/"README.md").is_file() or not (Q/"submit.py").is_file():
                out["state"]="waiting_for_shared_queue"
            else:
                r1=pilot(1)
                jobs=[]
                out["round1"]=r1
                if r1=="passed":
                    jobs=job_batch(1,required)
                    out["round1_pilot_upper_gpu_hours"]=estimate(read(OUTPUT/"smoke_cuda_r1.json")["measurements"],required)
                book=read(RUN/"gpu_seconds.json") if (RUN/"gpu_seconds.json").exists() else {}
                used={r:sum(v["seconds"] for v in book.values() if v["round"]==str(r))/3600 for r in (1,2)}
                out["charged_gpu_hours"]=used
                for seed in (12,13):
                    if not jobs or not all(s=="complete" for s in summary(jobs).values()):
                        break
                    needed=sum(v["seconds"] for k,v in book.items() if k.startswith("t30-r1-") and k.endswith("finetune-s11"))*1.15/3600
                    admitted=RUN/f"optional_s{seed}.json"
                    if not admitted.exists() and needed>0 and 9.5-used[1]>=needed:
                        dump(admitted,dict(projected_hours=needed))
                    if not admitted.exists():
                        out["optional_seed_status"]=f"seed {seed} skipped; remaining budget below seed-11 measured time plus 15 percent"
                        break
                    jobs+=job_batch(1,[("finetune",seed)])
                if HANDOFF.exists() and HANDOFF.stat().st_mtime<=deadline:
                    out["round2"]=pilot(2)
                    if out["round2"]=="passed":
                        jobs+=job_batch(2,[("probe",11),("finetune",11)])
                elif now>=deadline:
                    out["round2"]="skipped: no task-29 winner handoff within 72 hours"
                else:
                    out["round2"]="waiting_for_task29_handoff"
                states=summary(jobs)
                out["jobs"]=states
                out["folds_completed"]=sum(len(list((PRIVATE/"fits"/k).glob("fold*.npz"))) for k in jobs)
                out["shared_dispatcher_status"]=(read(Q/"state.json").get("time") if (Q/"state.json").exists() else "awaiting dispatcher heartbeat")
                sig=tuple(sorted(k for k,v in states.items() if v=="complete"))
                if sig!=last_signature:
                    refresh()
                    last_signature=sig
                out["state"]="tracking"
                if out["round2"]!="waiting_for_task29_handoff" and not out["round2"].startswith("pilot_queued") and not r1.startswith("pilot_queued") and all(v not in ("active","queued") for v in states.values()):
                    out["state"]="complete" if all(v=="complete" for v in states.values()) and "failed" not in r1+out["round2"] else "ended_with_incomplete_jobs"
            dump(status,out)
            if out["state"] in ("complete","ended_with_incomplete_jobs"):
                return
        except Exception as err:
            out.update(state="retrying",error=repr(err))
            dump(status,out)
            print(utc(now),repr(err),flush=True)
        time.sleep(30)

if __name__=="__main__":
    main()
