"""Durable task-30 P2 submissions. Only task 29 dispatches GPU processes."""
import fcntl,subprocess,sys,time
from datetime import datetime,timezone
from common import *
from follow import Q,ENTRY,utc,pilot,submit
from decision import decide,D
from report import refresh

def ticket(task,method,rd):
    tag=f"t30r-r{rd}-{task}-{method}"
    logical=name(task,method,11,rd)
    fit=PRIVATE/"fits"/logical
    if len(list(fit.glob("fold*.npz")))==5:
        return "complete"
    reserve=read(OUTPUT/f"smoke_cuda_r{rd}.json")["measurements"]["asd" if task=="asd" else "sz_cobre"]
    calibrate="finetune" if method=="warmft" else method.removesuffix("fix")
    mib=reserve[calibrate]["reserve_mib"]
    # An immutable new queue ticket points to the old logical fit for original methods.
    argv=["worker",task,method,"11",str(rd)]+(["--supplement"] if rd==1 else [])
    for attempt in range(2):
        id_=tag if attempt==0 else tag+"-retry"
        p=Q/"receipts"/(id_+".json")
        if not p.exists():
            if not (Q/"jobs"/(id_+".json")).exists():
                submit(id_,mib+attempt*1536,argv,HANDOFF if rd==2 else None)
            return "active" if (Q/"active"/(id_+".json")).exists() else "queued"
        rc=read(p)["returncode"]
        if rc==0:
            state=RUN/"progress"/(logical+".json")
            return read(state)["state"] if state.exists() else "incomplete"
        if rc not in (-9,-15,137,143) and "out of memory" not in (Q/"logs"/(id_+".log")).read_text(errors="replace")[-20000:].lower():
            return f"exit_{rc}"
    return "retry_exhausted"

def main():
    lock=(RUN/"follow.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.time()
    sig=None
    if (OUTPUT/"status.json").exists():
        start=read(OUTPUT/"status.json").get("repair_started",start)
    while True:
        now=time.time()
        out=dict(repair_started=start,updated_utc=utc(now),deadline_utc=utc(DEADLINE),host=os.uname().nodename,queue_priority="P2")
        try:
            receipt=Q/"receipts/t30r-cc200-diagnosis.json"
            if receipt.exists() and read(receipt)["returncode"]!=0:
                rc=read(receipt)["returncode"]
                log=(Q/"logs/t30r-cc200-diagnosis.log").read_text(errors="replace")[-24000:]
                retry_id="t30r-cc200-diagnosis-retry1"
                if rc in (-9,-15,137,143) or "out of memory" in log.lower():
                    if not (Q/"jobs"/(retry_id+".json")).exists():
                        subprocess.run([sys.executable,str(Q/"submit.py"),"--id",retry_id,"--priority","P2","--reserve-mib","6100",
                                        "--cwd",str(RUN),"--","/bin/bash",str(ENTRY.parent/"repair/run.sh"),"diagnose"],check=True)
                    receipt=Q/"receipts"/(retry_id+".json")
                if receipt.exists() and read(receipt)["returncode"]!=0:
                    dump(D/"gpu_failed.json",read(receipt))
            decision=decide()
            states={}
            out["diagnosis"]=decision["state"] if decision else "running_before_supplement"
            if decision:
                # Bounded admission avoids charging several slow concurrent large C5 fits.
                order=[(t,"finetune") for t in ("asd","adhd","sz_pooled")]
                order += [(t,"scratch") for t in ("asd","sz_cobre","sz_ucla","sz_pooled","adhd")]
                order += [(t,"warmft") for t in TASKS]
                if (D/"cleared.json").exists():
                    order += [(t,m+"fix") for m in BASELINES for t in TASKS]
                open_jobs=0
                for t,m in order:
                    k=name(t,m,11,1)
                    if open_jobs<2:
                        states[k]=ticket(t,m,1)
                        open_jobs+=states[k] in ("queued","active")
                    else:
                        states[k]="waiting_for_earlier_fits"
            if HANDOFF.exists() and HANDOFF.stat().st_mtime<=DEADLINE:
                out["round2"]=pilot(2)
                if out["round2"]=="passed":
                    open_jobs=0
                    for m in ("probe","finetune","warmft"):
                        for t in TASKS:
                            k=name(t,m,11,2)
                            if open_jobs<2:
                                states[k]=ticket(t,m,2)
                                open_jobs+=states[k] in ("queued","active")
                            else:
                                states[k]="waiting_for_earlier_fits"
            else:
                out["round2"]="deadline_expired_without_handoff" if now>=DEADLINE else "waiting_for_amended_handoff"
            out["jobs"]=states
            book=read(RUN/"gpu_seconds.json")
            out["charged_gpu_hours"]={r:sum(v["seconds"] for v in book.values() if v["round"]==r)/3600 for r in ("1","2","3")}
            key=tuple(sorted(k for k,v in states.items() if v=="complete"))
            if key!=sig:
                refresh()
                sig=key
            out["state"]="tracking"
            if decision and out["round2"] not in ("waiting_for_amended_handoff","pilot_queued_or_active") and all(v not in ("queued","active","waiting_for_earlier_fits") for v in states.values()):
                out["state"]="complete" if all(v=="complete" for v in states.values()) and "failed" not in out["round2"] else "ended_with_incomplete_fits"
            dump(OUTPUT/"status.json",out)
            if out["state"]!="tracking":
                return
        except Exception as e:
            dump(OUTPUT/"status.json",dict(out,state="retrying",error=repr(e)))
            print(utc(now),repr(e),flush=True)
        time.sleep(25)
if __name__=="__main__":
    main()
