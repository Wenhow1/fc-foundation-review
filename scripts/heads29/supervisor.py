"""Run at most five single-thread workers and yield them to the seed readouts."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from report import ROOT,render

lock=(ROOT/'dispatch.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
tasks=['sz_cobre','sz_ucla','sz_pooled','adhd','asd']
workers={}

def seed_readout_active():
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try: args=p.read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if any(arg.startswith((b'E2-seed',b'D512-2L-seed')) for arg in args) and any(
            arg.endswith((b'/readout.sh',b'/sites_full.sh',b'/extract_screen.py',b'/readouts.py',b'/sites_full.py')) for arg in args):
            return True
    return False

def status(stage):
    tmp=ROOT/'status.new'
    tmp.write_text(json.dumps(dict(stage=stage,time=time.strftime('%F %T %z'),
        workers=list(workers),verified=len(list((ROOT/'aggregate').glob('*/*.json'))))))
    tmp.replace(ROOT/'status.json')

paused=False
while tasks or workers:
    busy=seed_readout_active()
    if busy!=paused:
        for proc in workers.values():
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGSTOP if busy else signal.SIGCONT)
                except ProcessLookupError:pass
        paused=busy
    if not paused:
        while tasks:
            task=tasks.pop(0)
            with (ROOT/(task+'.log')).open('a') as log:
                workers[task]=subprocess.Popen(['bash',str(ROOT/'go.sh'),'check_heads',task],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for task,p in list(workers.items()):
        if p.poll() is not None:
            if p.returncode:
                status('error '+task)
                raise RuntimeError(f'{task}: exit {p.returncode}')
            del workers[task]
    status('waiting for seed readouts' if busy else 'running')
    time.sleep(5)
render()
status('complete')
