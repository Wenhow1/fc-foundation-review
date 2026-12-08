"""Admission for new processes only. Never signal the parent pool or existing workers."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import time

BASE=Path('/data2/project-user/neurostorm_2d/fc_foundation/abide2_fmriprep_admission')
ROOT=BASE/'oom30'
G=2**30
def read(p):return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2));tmp.replace(p)
def proc_stamp(pid):return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[19]
def alive(r):
    try:return proc_stamp(r['pid'])==r['start']
    except (OSError,KeyError):return False
def cgroup(pid):
    return Path('/sys/fs/cgroup')/Path(f'/proc/{pid}/cgroup').read_text().strip().split('::',1)[1].lstrip('/')
def available():
    return int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])*1024
def reserve(budget,kind):
    state=ROOT/'admission.json'
    while True:
        if not state.exists():
            if kind=='ordinary':return
            time.sleep(2);continue
        phase=read(state)
        if not alive(phase):
            if kind=='ordinary':return
            raise RuntimeError('retry coordinator unavailable')
        with (ROOT/'admission.lock').open('a') as lk:
            fcntl.flock(lk,fcntl.LOCK_EX); phase=read(state)
            pid=os.getpid(); group=cgroup(pid)
            slots=ROOT/'admissions';slots.mkdir(exist_ok=True)
            entry=slots/(str(pid)+'.json')
            own=dict(pid=pid,start=proc_stamp(pid),budget=budget,kind=kind,group=str(group),stage='waiting')
            write(entry,own)
            live=[];prior_ordinary=False
            for path in slots.glob('*.json'):
                info=read(path)
                if not alive(info):continue
                if info['stage']=='admitted':live.append(info)
                elif kind=='ordinary' and info['kind']=='ordinary':
                    prior_ordinary |= (int(info['start']),info['pid']) < (int(own['start']),pid)
            spare=available()
            for x in live:
                try: anon=int(dict(line.split() for line in (Path(x['group'])/'memory.stat').read_text().splitlines())['anon'])
                except (OSError,KeyError):anon=0
                spare-=max(0,x['budget']*G-anon)
            # Reserve one lane for a queued retry in the mixed phase. Ordinary
            # dispatch order is still the original pool's; its active jobs are untouched.
            if kind=='ordinary' and phase['phase']=='mixed' and not any(x['kind']=='retry' for x in live):
                spare-=phase['budget']*G
            permitted=(phase['phase']=='mixed' or kind=='pilot' and phase['phase']=='pilot')
            if phase['phase']=='finished' and kind=='ordinary':return
            if permitted and not prior_ordinary and spare>=(budget+8)*G:
                own['stage']='admitted';write(entry,own);return
        time.sleep(5)
