"""Supervise the school GPU1 E10b placement. Own only the child started here."""
import sys
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/data2/project-user/neurostorm_2d/fc_foundation/school_move_3132/runs/arch25')
ARM, GPU = sys.argv[1:3] if len(sys.argv)>1 else ('E10b','1')
assert (ARM,GPU) in [('E10b','1'),('E18','0'),('E19','1'),('D512-2L','0'),('D1024-1L','1')]
DIR = ROOT/ARM
TRAIN = DIR/'train'


def query(*args):
    return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True)


def resources():
    uuid,free,temp = next(csv.reader(query('-i',GPU,'--query-gpu=uuid,memory.free,temperature.gpu').splitlines(),skipinitialspace=True))
    own = 0
    foreign = False
    for gpu,pid,memory in csv.reader(query('--query-compute-apps=gpu_uuid,pid,used_gpu_memory').splitlines(),skipinitialspace=True):
        if gpu != uuid:
            continue
        try:
            uid = Path('/proc',pid).stat().st_uid
        except FileNotFoundError:
            continue
        if uid == os.getuid():
            own += int(memory)
        else:
            foreign = True
    return int(free),int(temp),own,foreign


def event(name, **info):
    with (DIR/'placement.jsonl').open('a') as f:
        print(json.dumps(dict(time=time.strftime('%F %T %z'),event=name,**info)),file=f,flush=True)


def main():
    lock=(DIR/'school.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    capacity=DIR/'measure/capacity.json'
    child_mode=None
    child=None
    hot_since=None
    while not (TRAIN/'done.json').exists():
        free,temp,own,shared=resources()
        reserve=1024 if shared else 8192
        hot_since=(hot_since or time.monotonic()) if temp>85 else None
        if child is None:
            mode='train' if capacity.exists() else 'measure'
            cap=math.ceil((json.loads(capacity.read_text())['peak_MiB']*1.2+512)/128)*128 if mode=='train' else (20000 if ARM=='D1024-1L' and not shared else 10240)
            if temp<80 and free>=cap+reserve and (not shared or own+cap<=10240):
                with (DIR/'formal.log').open('a') as log:
                    args=['bash',str(ROOT/'E10b.sh'),mode,str(cap)] if ARM=='E10b' else ['bash',str(ROOT/'edge26/school.sh'),ARM,mode,GPU,str(cap)]
                    if ARM.startswith('D'):
                        args=['bash',str(ROOT/'d1127/school.sh'),ARM,mode,GPU,str(cap)]
                    child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
                    child_mode=mode
                event('start_or_resume',mode=mode,pid=child.pid,budget=cap,free=free,temp=temp)
        elif child.poll() is not None:
            if child.returncode==8 or (child.returncode==0 and child_mode=='measure' and capacity.is_file()):
                child=None
            else:
                event('exit',code=child.returncode)
                if not (TRAIN/'done.json').exists():raise RuntimeError('see formal.log')
        elif free<reserve or (shared and own>10240) or (hot_since and time.monotonic()-hot_since>300):
            child.terminate()
            child.wait()
            event('yield',free=free,temp=temp,own=own)
            child=None
        time.sleep(20)


if __name__=='__main__':
    main()
