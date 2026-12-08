"""Run the next registered development head when its assigned school card admits it."""
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from school_depth_guard import resources

ROOT=Path(__file__).resolve().parent
HEAD=sys.argv[1]
CARD={"H2":0,"H3":1}[HEAD]
DEST=ROOT/HEAD


def status(state, **fields):
    tmp=DEST/'status.new'
    tmp.write_text(json.dumps(dict(state=state,time=time.time(),gpu=CARD,**fields)))
    tmp.replace(DEST/'status.json')


def launch():
    os.umask(0o077)
    DEST.mkdir(exist_ok=True)
    lock=(DEST/'worker.lock').open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cmd=[sys.executable,'-Bu',str(ROOT/'school_neural_heads.py'),HEAD]
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             CUDA_VISIBLE_DEVICES="",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    flag=DEST/'yield.flag'
    flag.unlink(missing_ok=True)
    with (DEST/'train.log').open("a") as log:
        status("cpu_resume_check")
        for end in (1,2):
            subprocess.run(cmd+['smoke','--through',str(end)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        path=next((DEST/'smoke').rglob('history.json'))
        assert len(json.loads(path.read_text()))==2 and (path.parent/'best.pt').is_file()
        while not (DEST/'done.json').exists():
            peak=DEST/'peak.json'
            mode='train' if peak.exists() else 'measure'
            budget=max(1536,math.ceil((json.loads(peak.read_text())['reserved_mib']*1.25+1024)/128)*128) if peak.exists() else 2048
            available,temp,_=resources(CARD)
            if available<budget or temp>=80:
                status('waiting_for_card',mode=mode,temperature=temp,available=available,required=budget)
                time.sleep(20)
                continue
            flag.unlink(missing_ok=True)
            proc=subprocess.Popen(cmd+[mode,'--cap',str(budget)],env=dict(env,CUDA_VISIBLE_DEVICES=str(CARD)),
                                  stdout=log,stderr=subprocess.STDOUT)
            hot=None
            try:
                while proc.poll() is None:
                    available,temp,used=resources(CARD,proc.pid)
                    hot=(hot or time.monotonic()) if temp>85 else None
                    if available<budget or (hot and time.monotonic()-hot>=300):
                        flag.touch()
                    status(mode,pid=proc.pid,budget=budget,used=used,temperature=temp,yield_requested=flag.exists())
                    try: proc.wait(timeout=3 if mode=='measure' else 15)
                    except subprocess.TimeoutExpired: pass
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
            if proc.returncode==75:continue
            if proc.returncode:raise RuntimeError(f"{mode} returned {proc.returncode}")
        status("complete")


if __name__=="__main__":
    try:launch()
    except Exception as exc:
        status("failed",error=str(exc))
        raise
