"""Admit the two seeds independently; inspect only the requested school card."""
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

STAGE=Path(__file__).resolve().parent
B=STAGE.parent
school=sys.argv[1]=='school'
arm='D1024-2L-seed'+('12' if school else '13')
out=B/arm
out.mkdir(exist_ok=True)
def rd(p):return json.loads(p.read_text())
def status(stage,**kw):
    dst=out/'wide-status.json';tmp=dst.with_suffix('.new')
    tmp.write_text(json.dumps(dict(time=time.strftime('%F %T %z'),stage=stage,arm=arm,**kw)));tmp.replace(dst)
def cli(*args):
    return subprocess.check_output(args,text=True).strip()
def gpu(ours=None):
    uuid,total,free,temp=cli('nvidia-smi','-i','1','--query-gpu=uuid,memory.total,memory.free,temperature.gpu','--format=csv,noheader,nounits').split(', ')
    other=False;my=0;current=0
    for item in cli('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits').splitlines():
        u,p,m=item.split(', ')
        if u!=uuid:continue
        proc=Path('/proc')/p
        try:owner=proc.stat().st_uid
        except FileNotFoundError:continue
        if owner!=os.getuid():other=True
        elif int(p)==ours:current+=int(m)
        else:my+=int(m)
    headroom=1024 if other else 8192
    cap=int(free)+current-headroom
    if other:cap=min(cap,10240-my)
    return int(temp),cap,current
def school_job(mode,required):
    cmd=['bash',str(STAGE/'run.sh'),arm,mode]
    while True:
        temp,allowed,_=gpu()
        if temp>=80 or allowed<required:
            status('waiting for GPU1',temperature=temp,available_MiB=allowed,required_MiB=required);time.sleep(60);continue
        cap=allowed if mode=='measure' else required
        flag=out/'yield-at-epoch';flag.unlink(missing_ok=True)
        with (STAGE/(arm+'-'+mode+'.log')).open('a') as log:
            proc=subprocess.Popen(cmd+[str(cap)],stdout=log,stderr=subprocess.STDOUT)
        hot=None;peak=0
        while proc.poll() is None:
            temp,available,current=gpu(proc.pid);peak=max(peak,current)
            hot=(hot or time.monotonic()) if temp>85 else None
            if available<cap or (hot and time.monotonic()-hot>=300):
                if mode=='train':flag.touch()
            status('yield at epoch' if flag.exists() else mode,pid=proc.pid,budget_MiB=cap,observed_MiB=peak,temperature=temp,available_MiB=available)
            try:proc.wait(timeout=15 if mode=='measure' else 30)
            except subprocess.TimeoutExpired:pass
        if proc.returncode==75 and mode=='train':continue
        if proc.returncode:raise RuntimeError(f'{mode} exited {proc.returncode}')
        return peak
def auto_job(mode,budget):
    q=B.parents[1]/'queue';sys.path.insert(0,str(q))
    from submit import submit
    name=f'wide30-{arm}-{mode}'
    submit(dict(id=name,priority='P2',reserve_mib=budget,cwd=str(B),argv=['bash',str(STAGE/'run.sh'),arm,mode,str(budget)],requires_file=None,pace_file=None,reference_seconds=None))
    receipt=q/'receipts'/(name+'.json');status(mode,ticket=name,budget_MiB=budget)
    while not receipt.exists():time.sleep(5)
    if rd(receipt)['returncode']:raise RuntimeError(name+' failed')
def main():
    lock=(out/'wide.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status('CPU cross-epoch check')
    while not (out/'smoke/done.json').exists():time.sleep(4)
    assert rd(out/'smoke/done.json')==dict(epoch=2,updates=4)
    if not (out/'train/done.json').exists():
        if school:
            if not (out/'measure/capacity.json').exists():observed=school_job('measure',8476)
            else:observed=0
            peak=max(rd(out/'measure/capacity.json')['peak_MiB'],observed)
            budget=math.ceil((peak+256)/128)*128
            school_job('train',budget)
        else:
            auto_job('measure',12288)
            peak=rd(out/'measure/capacity.json')['peak_MiB']
            budget=math.ceil((peak*1.2+512)/128)*128
            other=rd(B/'KSelect/measure/capacity.json')['peak_MiB']
            reserved=max(rd(B.parents[1]/'queue/jobs/follow30-KSelect-train.json')['reserve_mib'],other)
            total=int(cli('nvidia-smi','-i','0','--query-gpu=memory.total','--format=csv,noheader,nounits'))
            assert budget+reserved+512<=total
            auto_job('train',budget)
    assert rd(out/'train/done.json')==dict(epoch=20,updates=82260)
    status('training complete, ready for frozen readouts')
if __name__=='__main__':
    try:main()
    except Exception as err:status('error',reason=str(err));raise
