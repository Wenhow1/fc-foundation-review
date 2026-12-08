"""Task 21 CPU gate through two executions of each formal training entry."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from task21 import ABLATIONS, SUP

D = Path(__file__).resolve().parent


def check(tag):
    job = D/'jobs'/tag
    smoke = job/'smoke'
    job.mkdir(parents=True, exist_ok=True)
    if (smoke/'restore-verified.json').is_file() or (job/'failed.json').is_file():
        return
    entry = 'task21_supervised.py' if tag==SUP else 'train_task21.py'
    try:
        with (job/'smoke.log').open('a') as log:
            for epoch in (1,2):
                subprocess.run(['bash',str(D/'run.sh'),entry,tag,'smoke'],
                               env=dict(os.environ,THROUGH=str(epoch),CUDA_VISIBLE_DEVICES=''),
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            args = [entry,tag,'verify'] if tag==SUP else ['verify_smoke.py',str(smoke)]
            subprocess.run(['bash',str(D/'run.sh'),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
    except Exception as exc:
        (job/'failed.json').write_text(json.dumps(dict(mode='cpu-gate',reason=str(exc))))
        raise


if __name__=='__main__':
    os.umask(0o077)
    tags = tuple(sys.argv[1:]) or ABLATIONS
    assert all(tag in (*ABLATIONS,SUP) for tag in tags)
    with (D/('preflight21-'+('sup' if tags==(SUP,) else 'ablation')+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(check,tags))
