"""CPU admission via two official entry invocations and checked readback."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import subprocess
import sys

from registry import CONTINUATIONS, JOBS, Q, SHORT, job
sys.path.insert(0,str(Q))
from external16.protocol import write


def check(tag):
    folder = job(tag)
    smoke = folder/'smoke'
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'task22-smoke.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (smoke/'restore-verified.json').is_file():
            return
        try:
            with (folder/'smoke.log').open('a') as log:
                continuation = tag in CONTINUATIONS
                for epoch in ((21,22) if continuation else (1,2)):
                    subprocess.run(['bash',str(Q/'run.sh'),'task22/train22.py',tag,'smoke'],
                                   env=dict(os.environ,THROUGH=str(epoch),CUDA_VISIBLE_DEVICES=''),
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
                verifier = 'task22/verify_continuation.py' if continuation else 'verify_smoke.py'
                subprocess.run(['bash',str(Q/'run.sh'),verifier,str(smoke)],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        except subprocess.CalledProcessError as exc:
            write(folder/'failed.json',dict(mode='cpu-gate',code=exc.returncode))


if __name__=='__main__':
    tags = tuple(sys.argv[1:]) or SHORT
    assert set(tags)<=set(JOBS)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(check,tags))
