import datetime as dt, json, math, os, subprocess, sys, time
from pathlib import Path
from scale_queue import memory, put
from train22 import ROOT,OLD,PUB
from worker import read

ORDER=['C0_11','C5_11','C0_12','C0_13','C5_12','C5_13']
def now():return dt.datetime.now().astimezone().isoformat()
def main():
    from fcntl import flock,LOCK_EX,LOCK_NB
    ROOT.mkdir(exist_ok=True,parents=True);PUB.mkdir(exist_ok=True)
    lk=(ROOT/'queue.lock').open('a');flock(lk,LOCK_EX|LOCK_NB)
    pending=ORDER.copy();active={};events=[];failed={}
    mem={}
    for arm in ['C0','C5']:
        h=read(OLD/'aggregate'/(arm+'_epochs.json'))['history']
        mem[arm]=math.ceil(max(x['telemetry']['sampled_peak_MiB'] for x in h)+128)
    while active or pending:
        for tag,p in list(active.items()):
            rc=p.poll()
            if rc is None:continue
            del active[tag];events.append([now(),tag,'end',rc])
            if rc:failed[tag]=rc
        while pending:
            free,total,used=memory();tag=pending[0];arm,seed=tag.split('_')
            needed=sum(max(0,mem[t[:2]]-used.get(p.pid,0)) for t,p in active.items())
            if free-needed<mem[arm]+320:break
            pending.pop(0)
            with (ROOT/(tag+'.log')).open('a') as fp:
                active[tag]=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('train22.py')),arm,seed],stdout=fp,stderr=subprocess.STDOUT)
            events.append([now(),tag,'start'])
        put(PUB/'queue.json',dict(time=now(),active=list(active),pending=pending,failed=failed,events=events,reserve=mem,stage='train'))
        if active or pending:time.sleep(5)
    if failed:raise RuntimeError('workers failed: '+str(failed))
    put(PUB/'queue.json',dict(time=now(),active=[],pending=[],failed={},events=events,stage='probes'))
    for tag in ORDER:
        with (ROOT/(tag+'_probe.log')).open('a') as fp:
            subprocess.run([sys.executable,str(Path(__file__).with_name('endpoints22.py')),'probe',tag],stdout=fp,stderr=subprocess.STDOUT,check=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name('endpoints22.py')),'final'],check=True)
    put(PUB/'queue.json',dict(time=now(),active=[],pending=[],failed={},events=events,stage='complete'))
if __name__=='__main__':main()
