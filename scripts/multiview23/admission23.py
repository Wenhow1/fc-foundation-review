"""Read-only observations of task 22 for the shared AutoDL admission gate."""
import json
import time
from collections import deque
from pathlib import Path

PEOPLE = 4113
TAGS = tuple(f'{arm}_{seed}' for arm in ('C0','C5') for seed in (11,12,13))

def read(path):
    return json.loads(path.read_text())

def latest_update(directory):
    files=sorted(directory.glob('steps_[0-9][0-9].jsonl'),reverse=True)
    for p in files[:2]:
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-8192))
            lines=f.read().splitlines()
        for line in reversed(lines):
            try:
                return int(json.loads(line)['step'])
            except (ValueError,KeyError):
                continue
    return 0

def gpu_workers(usage):
    jobs={}
    for pid in usage:
        try:
            args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        except (OSError,PermissionError):
            continue
        if len(args)>=5 and args[-4].endswith(b'/task22/train22.py'):
            tag=args[-3].decode()+'_'+args[-2].decode()
            if tag in TAGS:jobs[tag]=pid
    return jobs

def priority_ready(queue,workers):
    entered={e[1] for e in queue['events'] if e[2]=='start'}
    if not set(TAGS)<=entered:return False
    finished={e[1] for e in queue['events'] if e[2]=='end' and e[3]==0}
    return 'C5_13' in workers or 'C5_13' in finished

def headroom(free,usage,workers,priority,active,needs):
    # Keep the historical task-22 peak available even while processes are between batches.
    reserve=priority.get('reserve',{'C0':4740,'C5':8714})
    other=sum(max(0,reserve[t[:2]]-usage.get(workers.get(t),0)) for t in priority['active'])
    own=sum(max(0,needs[t]-usage.get(p.pid,0)) for t,p in active.items())
    return max(0,free-other-own-512)

class Pace:
    def __init__(self,root,reference):
        self.root=root
        self.reference=reference['groups']
        self.factor=reference['threshold_multiplier']
        self.windows={}
        self.before={}
        self.exposed=False
        self.after_launch=None

    def history(self,tag):
        path=self.root/'aggregate'/(tag+'_epochs.json')
        return read(path)['history'] if path.is_file() else []

    def mark(self,tags,formal=False):
        if not self.exposed:
            self.before={tag:len(self.history(tag)) for tag in tags}
            self.exposed=True
        if formal:
            self.windows.clear()
            self.after_launch=time.monotonic()

    def observe(self,tags):
        if not self.exposed:return {}
        reasons={}
        now=time.monotonic()
        for tag in tags:
            budget=self.reference[tag]['seconds']*self.factor
            history=self.history(tag)
            if len(history)>self.before.get(tag,0):
                last=history[-1]
                if last['epoch_seconds']>budget:
                    reasons[tag]=f"epoch {last['epoch']}: {last['epoch_seconds']/60:.2f} min"
                    continue
            step=latest_update(self.root/tag)
            window=self.windows.setdefault(tag,deque())
            if not window or step!=window[-1][1]:window.append((now,step))
            while len(window)>2 and now-window[1][0]>=180:window.popleft()
            # Include time since the last log entry so a stalled job also closes admission.
            elapsed=now-window[0][0]; progress=step-window[0][1]
            if step and elapsed>=150 and elapsed*PEOPLE > (progress+50)*budget:
                reasons[tag]=f"recent {progress} updates in {elapsed:.0f} s"
            elif self.after_launch is not None and now-self.after_launch<150:
                reasons[tag]='observing throughput after last launch'
        return reasons
