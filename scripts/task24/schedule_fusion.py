"""Admit Task 24 after the existing training and ALLV paired readout."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

D = Path(__file__).resolve().parent
Q = D.parent
RESULTS = D/'results'
TASKS = ('asd','adhd','ucla')
ANCHOR = 'ALLV-C3ns-half'
PRECEDING = ('Z5-allz','C2-continue-half','2L-half-continue','FM14-asd',
             'J6-cap25','J6-cap25-eqClean')
GPU_MIB = 3072
MEMORY_GIB = 8


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def status(state, **values):
    dest = RESULTS/'queue.json'
    partial = dest.with_suffix('.next')
    partial.write_text(json.dumps(dict(state=state,time=time.time(),**values))+'\n')
    partial.replace(dest)


def train_path(tag):
    return Q/'jobs'/tag


def allowed():
    for tag in PRECEDING:
        folder = train_path(tag)
        if not any((folder/name).is_file() for name in ('train/done.json','failed.json','train/status.json')):
            return 'preceding training',tag
    if not (train_path(ANCHOR)/'train/done.json').is_file():
        return 'ALLV training',ANCHOR
    if not (Q/'task22/results/allviews20.json').is_file():
        return 'ALLV paired readout',ANCHOR
    known = read(Q/'queue.json')
    used = sum(v[2] for v in known.get('active',{}).values())+known.get('other_reserved',0)
    if used+GPU_MIB>30*1024:
        return 'GPU registration budget',used
    free = int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free',
                                       '--format=csv,noheader,nounits'],text=True))
    if free<GPU_MIB+2048:
        return 'GPU free memory',free
    max_bytes = Path('/sys/fs/cgroup/memory.max').read_text().strip()
    if max_bytes!='max':
        current = int(Path('/sys/fs/cgroup/memory.current').read_text())
        if int(max_bytes)-current<MEMORY_GIB*2**30:
            return 'host memory',current
    if shutil.disk_usage(D).free < 2**30:
        return 'working space',str(D)
    return None


def main():
    os.umask(0o077)
    RESULTS.mkdir(exist_ok=True)
    tmp = Path('/dev/shm/fc-task24')
    tmp.mkdir(exist_ok=True,mode=0o700)
    env = dict(os.environ,TMPDIR=str(tmp),TASK24_GPU_MIB=str(GPU_MIB),CUDA_VISIBLE_DEVICES='0')
    with (D/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed in (11,12,13,14):
            for task in TASKS:
                tag = f'C3ns-s{seed}-half'
                unit = D/'private'/'native-overlap-mm-v1'/tag/task
                result = RESULTS/f'{tag}-{task}.json'
                if result.is_file() and (unit/'train/complete.json').is_file():
                    continue
                if seed>=13:
                    assert all((RESULTS/f'C3ns-s{s}-half-{t}.json').is_file()
                               for s in (11,12) for t in TASKS)
                while gap:=allowed():
                    status('waiting',task=task,seed=seed,reason=gap[0],resource=gap[1],
                           cpu_mem_gib=MEMORY_GIB,gpu_mib=GPU_MIB)
                    time.sleep(30)
                command = ['bash',str(Q/'run.sh'),'task24/fusion_readout.py',task,str(seed)]
                for mode,marker in (('smoke','restore-verified.json'),('train','complete.json')):
                    if (unit/mode/marker).is_file():
                        continue
                    unit.mkdir(parents=True,exist_ok=True)
                    status(mode,task=task,seed=seed,cpu_mem_gib=MEMORY_GIB,gpu_mib=GPU_MIB)
                    with (unit/f'{mode}.log').open('a') as log:
                        proc = subprocess.run([*command,mode],env=env,stdout=log,stderr=subprocess.STDOUT)
                    if proc.returncode or not (unit/mode/marker).is_file():
                        status('failed',task=task,seed=seed,phase=mode,returncode=proc.returncode)
                        return 1
        status('complete',seeds=[11,12,13,14])
    return 0


if __name__=='__main__':
    raise SystemExit(main())
