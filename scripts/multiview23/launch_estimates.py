"""Produce a single aggregate launch report after M1 has a measurable formal trajectory."""
from datetime import datetime,timedelta
from pathlib import Path
from statistics import median
from admission23 import PEOPLE,TAGS,latest_update,read

ARMS=('M1','M2','M3','M4')

def train_rate(directory,started):
    files=sorted(directory.glob('steps_*.jsonl'))
    step=latest_update(directory)
    if step<200 or not files:return None
    origin=started.timestamp()
    elapsed=max(0,files[-1].stat().st_mtime-origin)
    return elapsed*PEOPLE/step if elapsed else None

def simulate(estimates,remaining,pending,memory,total,wait,multiplier):
    live={t:remaining[t]*estimates[t]*multiplier for t in remaining}
    queue=list(pending);ends={};clock=0
    while live or queue:
        available=total-sum(memory[t] for t in live)
        while queue and (not wait or not any(t in TAGS for t in live)) and memory[queue[0]]<=available:
            tag=queue.pop(0);available-=memory[tag]
            live[tag]=clock+10*estimates[tag]*multiplier
        if not live:break
        clock=min(live.values())
        for tag in [t for t,v in live.items() if v<=clock]:
            ends[tag]=clock;del live[tag]
    return ends

def report(root,old,priority,baseline,events,needs,total,free,usage,workers,active):
    if (root/'aggregate'/'first_launch.json').exists():return
    starts={t:datetime.fromisoformat(ts) for ts,t,kind,*_ in events if kind=='start'}
    if 'M1' not in starts:return
    rate=train_rate(root/'M1',starts['M1'])
    if not rate:return
    moment=datetime.now().astimezone();rate*=1.04  # explicit allowance for end-of-epoch validation
    mem={};seconds={};rem={};details={}
    reserve=priority.get('reserve',{'C0':4740,'C5':8714})
    for tag in TAGS:
        mem[tag]=reserve[tag[:2]]
        if tag not in priority['active']:
            details[tag]={'state':'completed training' if tag not in priority.get('failed',{}) else 'failed',
                          'ended_at':next((e[0] for e in priority['events'] if e[1:3]==[tag,'end']),'—')};continue
        p=old/'aggregate'/(tag+'_epochs.json'); h=read(p)['history'] if p.exists() else []
        s=latest_update(old/tag)
        measured=[r['epoch_seconds'] for r in h if 'epoch_seconds' in r and (tag[-2:]!='11' or r['epoch']>10)]
        seconds[tag]=median(measured[-3:]) if measured else baseline[tag]['seconds']
        rem[tag]=max(0,20-max(len(h),s/PEOPLE))
        details[tag]=dict(state='training',rate_min=seconds[tag]/60,completed_epochs=len(h),latest_update=s)
    cap={}
    for arm in ARMS:
        p=root/'aggregate'/(arm+'_capacity.json')
        if p.exists():cap[arm]=read(p)
    pending=[]
    for arm in ARMS:
        same='M1' if arm in ('M1','M2') else 'M3'
        calibration=cap.get(arm,cap.get(same,{}))
        ratio=calibration.get('seconds_per_sample',0)/cap['M1']['seconds_per_sample'] if calibration else 0
        factor=ratio if ratio>0 else (1 if same=='M1' else 1.5)
        mem[arm]=needs.get(arm,needs.get(same,int(needs['M1']*(1 if same=='M1' else 1.35))))
        seconds[arm]=rate*factor
        own=train_rate(root/arm,starts[arm]) if arm in starts else None
        if own:seconds[arm]=own*1.04
        details[arm]=dict(state='training' if arm in starts else 'queued',rate_min=seconds[arm]/60,
                          basis='formal steps + 4% evaluation' if own else 'same-input GPU timing ratio × M1 estimate' if ratio else 'projection: M3/M4 at 1.5 × M1 epoch time')
        if arm in starts:rem[arm]=max(0,10-latest_update(root/arm)/PEOPLE)
        else:pending.append(arm)
    managed=set(workers.values())|{p.pid for p in active.values()}
    external=max(0,total-free-sum(usage.get(pid,0) for pid in managed))
    budget=total-external-512
    fast=simulate(seconds,rem,pending,mem,budget,False,.9)
    slow=simulate(seconds,rem,pending,mem,budget,True,1.3)
    for tag in fast.keys() & slow.keys():
        details[tag]['finish_window']=[(moment+timedelta(seconds=v)).isoformat(timespec='minutes') for v in (fast[tag],slow[tag])]
    from scale_queue import put
    put(root/'aggregate'/'first_launch.json',dict(time=moment.isoformat(),m1_started=starts['M1'].isoformat(),m1_observed_updates=latest_update(root/'M1'),groups=details,
        assumptions='Early scenario adds fitting jobs in queue order at 0.9x estimated time. Late scenario holds further jobs until task 22 finishes at 1.3x time. Training only; scenario ranges are not statistical intervals.'))
