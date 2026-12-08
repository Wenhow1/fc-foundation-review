"""One assigned depth per school card. Only the child owned by this guard may yield."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parents[1] / "school_move_3132/runs/arch25/Mask75-seed13"


def query(args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True).splitlines()


def resources(card, child=None):
    uuid, free, temp = query(["-i", str(card), "--query-gpu=uuid,memory.free,temperature.gpu"])[0].split(", ")
    other = False
    own = current = 0
    usage = {}
    for line in query(["--query-compute-apps=gpu_uuid,pid,used_memory"]):
        u, p, mb = line.split(", ")
        if u != uuid:
            continue
        try:
            uid = Path("/proc",p).stat().st_uid
        except FileNotFoundError:
            continue
        if uid != os.getuid():
            other = True
        elif int(p) == child:
            current += int(mb)
        else:
            own += int(mb)
            usage[int(p)] = int(mb)
    pending = 0
    if card == 0 and not (OLD / "train/done.json").exists():
        status = json.loads((OLD / "wide-status.json").read_text())
        pending = max(0, max(4608, status.get("budget_MiB", 0)) - usage.get(status.get("pid"), 0))
    available = int(free) + current - pending - (1024 if other else 8192)
    if other:
        available = min(available, 10240 - own - pending)
    return available, int(temp), current


def guard(card, depth, task=None):
    dest = ROOT / f"{depth}L"
    dest.mkdir(exist_ok=True)
    def status(state, **fields):
        temp = dest / "status.new"
        temp.write_text(json.dumps(dict(at=time.time(),state=state,device=card,depth=depth,task=task,**fields)))
        temp.replace(dest / "status.json")
    def cmd(mode,*args):
        return ["bash", str(ROOT / "run.sh"), "school_depth.py", mode, str(depth), *map(str,args), *(["--task",task] if task else [])]
    lock = (dest/"guard.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with (dest / "run.log").open("a") as log:
            status("cpu_resume_smoke")
            for e in (1,2):
                subprocess.run(cmd("smoke","--through",e),env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            run_subdir = Path("only-" + task) if task else Path(".")
            smoke = dest/"smoke"/run_subdir/(task or "ucla")/"fold0/inner0"
            assert len(json.loads((smoke/"history.json").read_text())) == 2 and (smoke/"best.pt").exists()
            measure = dest/"measure"/run_subdir/"peak.json"
            flag = dest/"yield.flag"
            while not (dest/"train"/run_subdir/"done.json").is_file():
                mode = "train" if measure.is_file() else "measure"
                receipt = json.loads(measure.read_text()) if measure.is_file() else {}
                required = (math.ceil(max(receipt["reserved_mib"]*1.25+1024, receipt.get("observed_mib",0)+256)/128)*128
                            if receipt else (2304 if task=="asd" else 4608))
                allowed,temp,_ = resources(card)
                if temp>=80 or allowed<required:
                    status("waiting",stage=mode,temperature=temp,available_mib=allowed,required_mib=required)
                    time.sleep(30)
                    continue
                cap = int(min(allowed-128, 5120 if depth==1 else 7168)) if mode=="measure" else required
                flag.unlink(missing_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card))
                p = subprocess.Popen(cmd(mode,"--cap",cap),stdout=log,stderr=subprocess.STDOUT,env=env)
                hot_since = None
                high = 0
                try:
                    while p.poll() is None:
                        allowed,temp,used = resources(card,p.pid)
                        high = max(high,used)
                        hot_since = (hot_since or time.monotonic()) if temp>85 else None
                        should_yield = allowed<cap or (hot_since and time.monotonic()-hot_since>=300)
                        if should_yield:
                            if mode=="measure":
                                p.terminate()
                            else:
                                flag.touch()
                        status("yield_at_epoch" if flag.exists() else mode,pid=p.pid,temperature=temp,
                               budget_mib=cap,available_mib=allowed,observed_mib=high)
                        try:
                            p.wait(timeout=1 if mode=="measure" else 30)
                        except subprocess.TimeoutExpired:
                            pass
                finally:
                    if p.poll() is None:
                        p.terminate()
                        p.wait()
                if p.returncode==75 or (mode=="measure" and p.returncode==-15):
                    time.sleep(30)
                    continue
                if p.returncode:
                    raise RuntimeError(f"{mode} exited {p.returncode}, see run.log")
                if mode=="measure":
                    peak=json.loads(measure.read_text())
                    peak["observed_mib"]=high
                    tmp=measure.with_suffix(".new")
                    tmp.write_text(json.dumps(peak))
                    tmp.replace(measure)
            status("complete")
    except Exception as exc:
        status("failed",error=str(exc))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("card",type=int,choices=(0,1))
    parser.add_argument("depth",type=int,choices=(1,2))
    args=parser.parse_args()
    os.umask(0o077)
    if args.depth == 1:
        for task in ("asd", "ucla", "adhd"):
            guard(args.card, args.depth, task)
    else:
        guard(args.card,args.depth)
