"""School-side CPU bridge. Only final weights and aggregate diagnostic tables cross machines."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT.parent/"school_move_3132"
sys.path.insert(0,str(RUNTIME))
from guard import remote,sync

AUTO="/root/autodl-tmp/fc/runs"
def run_once(arm):
    local=ROOT/arm
    dest=f"{AUTO}/task39/{arm}"
    reference=RUNTIME/"runs/task38/X0"
    if not all((reference/name).is_file() for name in ("alignment.private.npz","heldout_retrieval.json")):
        return False
    if not remote(f"test -s {dest}/done.json && echo ready || true").strip():
        return False
    if json.loads(remote(f"cat {dest}/done.json"))["epoch"]!=10:
        raise ValueError("Expected epoch 10")
    expected=remote(f"sha256sum {dest}/last.pt").decode().split()[0]
    ck=local/"heldout-final.pt"
    if not ck.exists() or hashlib.sha256(ck.read_bytes()).hexdigest()!=expected:
        tmp=ck.with_suffix(".incoming")
        sync(dest+"/last.pt",tmp,False)
        assert hashlib.sha256(tmp.read_bytes()).hexdigest()==expected
        tmp.replace(ck)
    env={**os.environ,"TASK39_ROOT":str(ROOT),"TASK38_OPS":str(RUNTIME/"ops/task38"),"CUDA_VISIBLE_DEVICES":""}
    with (local/"heldout.log").open("ab") as log:
        subprocess.run(["nice","-n","15","bash","entry.sh","../task39/ops/heldout39.py",arm],
                       cwd=RUNTIME,env=env,stdout=log,stderr=log,check=True)
    for name in ("heldout_retrieval.json","heldout_vs_X0.json"):
        src=local/name
        if name=="heldout_retrieval.json":
            assert json.loads(src.read_text())["checkpoint_sha256"]==expected
        sync(src,dest+"/"+name+".incoming")
        digest=hashlib.sha256(src.read_bytes()).hexdigest()
        remote(f"echo '{digest}  {dest}/{name}.incoming' | sha256sum -c --status && mv {dest}/{name}.incoming {dest}/{name}")
    (local/"heldout_uploaded.ok").touch()
    return True


if __name__=="__main__":
    lock=(ROOT/"heldout.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        for arm in ("K1","K1P"):
            if not (ROOT/arm/"heldout_uploaded.ok").exists():
                try:
                    run_once(arm)
                except Exception as exc:
                    print(time.time(),arm,repr(exc),flush=True)
        if all((ROOT/arm/"heldout_uploaded.ok").exists() for arm in ("K1","K1P")):
            break
        time.sleep(60)
