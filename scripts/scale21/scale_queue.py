"""Standalone AutoDL queue. Run in screen; all participants and model states stay on the data disk."""
import datetime as dt
import math
import subprocess
import sys
import time
from pathlib import Path
from configs import GRID, ORDER, RUN, RELEASE
import json
import os
import fcntl


def put(p,value):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)


def read(p):
    return json.loads(p.read_text())


def stamp():
    return dt.datetime.now().astimezone().isoformat()


def memory():
    output=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,memory.total","--format=csv,noheader,nounits"],text=True)
    free,total=map(int,output.strip().split(","))
    processes=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True)
    usage={}
    for line in processes.splitlines():
        pid,used=line.split(",")
        if pid.strip().isdigit() and used.strip().isdigit():usage[int(pid)]=int(used)
    return free,total,usage


def spawn(phase,arm):
    dest=RUN/arm;dest.mkdir(exist_ok=True)
    with (dest/(phase+".log")).open("a") as f:
        return subprocess.Popen([sys.executable,"-u",str(Path(__file__).with_name("worker.py")),phase,arm],stdout=f,stderr=subprocess.STDOUT)


def done(phase,arm):
    if phase=="pilot":return (RELEASE/(arm+"_pilot.json")).is_file()
    path=RELEASE/(arm+"_epochs.json")
    return path.is_file() and len(read(path)["history"])==10


def schedule(phase,needs,timeline):
    active={}
    pending=[a for a in ORDER if not done(phase,a)]
    while active or pending:
        for a,p in list(active.items()):
            status=p.poll()
            if status is None:continue
            del active[a]
            if status!=0 or not done(phase,a):
                # A resource failure can only resume from an already durable boundary;
                # never silently rerun a scientific result or change a configuration.
                put(RELEASE/"fault.json",dict(arm=a,phase=phase,code=status,time=stamp()))
                raise RuntimeError(f"{a} {phase} stopped; inspect log")
            timeline.append(dict(time=stamp(),arm=a,event=phase+"_end"))
        while pending:
            free,total,usage=memory()
            reserve=sum(max(0,needs[a]-usage.get(p.pid,0)) for a,p in active.items())
            a=pending[0]
            if free-reserve<needs[a]+768:
                if not active and needs[a]+768>total:
                    raise RuntimeError(f"{a} exceeds single GPU capacity")
                break
            pending.pop(0);active[a]=spawn(phase,a)
            timeline.append(dict(time=stamp(),arm=a,event=phase+"_start",concurrent=list(active)))
        put(RELEASE/"queue.json",dict(time=stamp(),phase=phase,active=list(active),pending=pending,
                                      reserve_MiB=needs,timeline=timeline))
        if active or pending:time.sleep(3)


def summarize():
    summary={}
    for arm in ORDER:
        state=read(RELEASE/(arm+"_epochs.json"))
        h=state["history"]
        assert len(h)==10 and h[-1]["updates"]==41130
        final=h[-1]["hcp"]["E"][1]
        flags=state["flags"]
        abnormal=any(key in flags for key in ["nonfinite_loss","below_PCA","drop_gt5","nonfinite_score"])
        summary[arm]=dict(REST2=final,REST1=h[-1]["hcp"]["E"][0],flags=flags,abnormal=abnormal,
                          parameters=state["parameters"]["total"])
    ranking=sorted(ORDER,key=lambda a:(-summary[a]["REST2"],a))
    selected=[a for a in ranking if a!="C0" and not summary[a]["abnormal"]][:2]
    put(RELEASE/"final.json",dict(time=stamp(),arms=summary,ranking=ranking,selected=selected,
        W512_confirmation_lr=.00025 if summary["C5"]["REST2"]>summary["C3"]["REST2"] else .0005,
        confirmation_started=False))


def main():
    RUN.mkdir(parents=True,exist_ok=True);RELEASE.mkdir(exist_ok=True)
    with (RUN/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=RELEASE/"queue.json"
        timeline=read(old)["timeline"] if old.exists() else []
        capacities={}
        for a in ORDER:
            p=RELEASE/(a+"_capacity.json")
            if not p.exists():
                child=spawn("measure",a)
                if child.wait()!=0:raise RuntimeError(f"capacity test failed for {a}")
            capacities[a]=read(p)
        needs={a:math.ceil(v["process_MiB"]*1.10+256) for a,v in capacities.items()}
        schedule("pilot",needs,timeline)
        for a in ORDER:
            z=read(RELEASE/(a+"_pilot.json"))
            needs[a]=math.ceil(max(z["process_MiB"],z["peak_reserved_MiB"]+700,capacities[a]["process_MiB"])*1.08+128)
        schedule("train",needs,timeline)
        summarize()
        put(RELEASE/"queue.json",dict(time=stamp(),phase="complete",active=[],pending=[],reserve_MiB=needs,timeline=timeline))


if __name__=="__main__":
    main()
