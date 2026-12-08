"""CPU watcher. Score each completed task 39 checkpoint once the X0 reference is ready."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from queue39 import ARMS, ROOT, RUN


def x0_ready(folder):
    done = folder/"done.json"
    return (done.is_file() and json.loads(done.read_text()).get("epoch") == 10
            and (folder/"evaluated.ok").is_file() and (folder/"heldout_retrieval.json").is_file())


def shared_release_ready():
    # Main commit 0b7c8f2 publishes the same finite N×d ROI readout and evaluation
    # entry for both tasks. Material-specific weights still use the native factory.
    expected = {
        "task38/eval.sh":"e72a2f31e60b5610f41df142a4ab023e8d3e9913eb4326bff9b99e5aba28a75e",
        "task39/eval.sh":"277dede3a63993ee52553cc5e0e9b7f977dc967e8ab628448e56d4cdbfb125c0",
        "task38/factory38.py":"1f3466fd3ec5b840628bbe86e5884ccd6869faf89a1540449dd1a5423f10dd81",
        "task39/factory39.py":"2ad0de3973751ab6d1d76f15d383233a84af95fc99fb40617552585336506531",
    }
    return all(hashlib.sha256((ROOT/"ops"/name).read_bytes()).hexdigest()==digest
               for name,digest in expected.items())


def score(arm):
    dest=RUN/arm
    if (dest/"evaluated.ok").exists() or not (dest/"done.json").exists():
        return
    if json.loads((dest/"done.json").read_text())["epoch"]!=10:
        raise ValueError("Expected completed epoch 10")
    with (dest/"evaluation.log").open("ab") as log:
        subprocess.run(["bash",str(ROOT/"ops/task39/eval.sh"),arm],cwd=ROOT,
                       env={**os.environ,"CUDA_VISIBLE_DEVICES":""},stdout=log,stderr=log,check=True)


def monitor():
    lock=(RUN/"dependency.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            reference_ready=x0_ready(ROOT/"runs/task38/X0")
            if reference_ready or shared_release_ready():
                for arm in ARMS:
                    score(arm)
                if reference_ready and all((RUN/arm/name).is_file() for arm in ARMS
                       for name in ("evaluated.ok","heldout_retrieval.json","heldout_vs_X0.json")):
                    path=ROOT/"ops/task39/decision.py"
                    env={**os.environ,"PYTHONPATH":str(ROOT/"ops/task38"),"CUDA_VISIBLE_DEVICES":""}
                    subprocess.run([sys.executable,str(path),str(RUN),str(ROOT/"runs/task38/X0")],
                                   env=env,check=True)
                    return
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as err:
            print(time.time(),str(err),flush=True)
        time.sleep(60)


if __name__=="__main__":
    monitor()
