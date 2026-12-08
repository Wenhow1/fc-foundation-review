"""School CPU: new-bank calibration → real epoch smoke → AutoDL measurement → P3 training."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root=Path(__file__).resolve().parents[1]
runtime=root.parent/"school_move_3132"
sys.path.insert(0,str(runtime))
from guard import remote, sync
from materials import verify_bank
auto="/root/autodl-tmp/fc"
arms=("K1","K1P")


def epoch_check(arm):
    receipt=root/"epoch_smoke"/arm/"passed.json"
    if receipt.is_file():
        return
    env={**os.environ,"TASK39_ROOT":str(root),"TASK38_OPS":str(root/"ops/reference38"),
         "CUDA_VISIBLE_DEVICES":""}
    with (root/"logs"/(arm+"-epochs-s45.log")).open("ab") as log:
        subprocess.run(["nice","-n","15","bash","entry.sh","../task39/ops/epoch_smoke.py",arm],
                       cwd=runtime,env=env,stdout=log,stderr=log,check=True)


def upload(name):
    src=root/name
    dst=f"{auto}/runs/task39/{name}"
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    sync(src,dst+".incoming")
    remote(f"echo '{digest}  {dst}.incoming' | sha256sum -c --status && mv {dst}.incoming {dst}")


def admit():
    lock=(root/"admit.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not all((root/p).is_file() for p in ("calibration.json","K1P/check.json","audit.json")):
        time.sleep(15)
    verify_bank(root/"bank")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(epoch_check,arms))
    for name in ("calibration.json","K1P/check.json","audit.json","bank/material.json",
                 *(f"epoch_smoke/{a}/passed.json" for a in arms)):
        upload(name)
    cmd=f"cd {auto} && envs/fc310/bin/python ops/task39/queue39.py "
    remote(cmd+"measure")
    while not remote(f"test -s {auto}/runs/task39/K1P/measure.json && echo yes || true").strip():
        time.sleep(20)
    remote(cmd+"train")
    sync(f"{auto}/runs/task39/train_tickets.json",root/"train_tickets.json",False)
    jobs=json.loads((root/"train_tickets.json").read_text())
    assert {j["id"] for j in jobs}=={"t39-s45-train-"+a for a in arms}
    print("Both new P3 jobs registered",flush=True)


if __name__=="__main__":
    while True:
        try:
            admit()
            break
        except BlockingIOError:
            raise
        except Exception as exc:
            print(time.time(),repr(exc),flush=True)
            time.sleep(45)
