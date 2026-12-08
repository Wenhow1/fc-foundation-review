"""Capacity measurements and ticket handoff to the existing AutoDL dispatcher."""
import fcntl
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import math

FC=Path('/root/autodl-tmp/fc');ROOT=FC/'runs/nov24_grid'
sys.path.insert(0,str(FC/'queue'))
from submit import submit
FIRST=['G1-25','G2-C1','G2-C2','G3'];SECOND=['G2-C0','G1-50']
ARMS=FIRST+SECOND
def read(p):return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,p)
def state(stage,**kw):write(ROOT/'status.json',dict(stage=stage,time=time.time(),**kw))
def checked_before():
    f=FC/'runs/atlas_mask_screen/reports/hold_epoch20.json'
    if not f.exists():return False
    r=read(f)
    assert r['passes']==all(r['panels'][p]['paired']['holdV4-holdV0'][1]>0 for p in ('Glasser379_REST2','Shen268'))
    return True
def measure(a):
    p=ROOT/a/'measure/capacity.json'
    if not p.exists():
        q=FC/'queue'
        # Measurements are brief shared-queue jobs too. Fit/monitor the largest full HCP case.
        ident='nov24-capacity-'+a
        submit(dict(id=ident,priority='P2',reserve_mib=15512,cwd=str(ROOT),argv=['bash',str(ROOT/'code/run.sh'),a,'measure','14900'],
                    requires_file=None,pace_file=None,reference_seconds=None))
        while not (q/'receipts'/(ident+'.json')).exists():time.sleep(8)
        if read(q/'receipts'/(ident+'.json'))['returncode'] or not p.exists():raise RuntimeError('capacity check failed: '+a)
    peak=read(p)['peak_MiB']
    # Full five-view backward + monitor, plus CUDA overhead/temporary validation headroom.
    return int(math.ceil((peak+max(1024,.15*peak))/128))*128
def ticket(a,cap,release,extra):
    ident='nov24-'+a
    submit(dict(id=ident,priority='P1' if a in FIRST else 'P2',reserve_mib=cap+extra,cwd=str(ROOT),
        argv=['bash',str(ROOT/'code/run.sh'),a,'train',str(cap)],requires_file=str(release) if release else None,pace_file=None,reference_seconds=None))
def main():
    os.umask(0o077)
    lock=(ROOT/'workflow.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state('awaiting_step0_and_cpu_checks')
    while not checked_before() or not all((ROOT/a/'smoke/done.json').exists() for a in ARMS):time.sleep(15)
    # Preserve the separately authorized, short GPU residual job's previously scheduled place.
    while not (FC/'queue/receipts/fusion-residual-s11.json').exists():time.sleep(15)
    caps={}
    for a in ARMS:
        state('capacity',current=a,completed=caps)
        caps[a]=measure(a)
    write(ROOT/'reports/capacity.json',caps)
    # When these four are the only tickets present and their hard caps leave
    # 2 GiB jointly, admit all four. Otherwise keep the usual per-ticket buffer.
    q=read(FC/'queue/state.json')
    sufficient=not q['active'] and not q['pending'] and sum(caps[a] for a in FIRST)+2048 <= q['memory_free_MiB']
    for a in FIRST:ticket(a,caps[a],None,0 if sufficient else 1536)
    # Once any first-wave job finishes, the first replacement may launch; the next
    # one also waits for the first replacement to start. Capacity is always checked.
    for i,a in enumerate(SECOND):ticket(a,caps[a],ROOT/f'release_{i+1}.ok',1536)
    while True:
        done=[a for a in ARMS if (ROOT/a/'train/done.json').is_file()]
        if done and not (ROOT/'release_1.ok').exists():(ROOT/'release_1.ok').touch()
        if len(done)>=2 and (ROOT/'G2-C0/train/pace.json').exists() and not (ROOT/'release_2.ok').exists():(ROOT/'release_2.ok').touch()
        scored=[a for a in ARMS if (ROOT/'reports'/(a+'.json')).exists()]
        q=read(FC/'queue/state.json')
        failed={k:v for k,v in q['finished'].items() if k.startswith('nov24-') and v}
        state('complete' if len(scored)==6 else 'active',done=done,scored=scored,capacity=caps,failed=failed)
        if len(scored)==6:return
        time.sleep(30)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        state('error',message=repr(exc));raise
