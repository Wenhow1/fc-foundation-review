"""AutoDL-only placement for the remaining D arms after both knowledge checkpoints."""
import json,sys,subprocess,time
from pathlib import Path
import dispatch as d
import fcntl,math

def ticket(a,mode,cap):
    name=f'd1127-{a}-{mode}';path=d.q/'jobs'/(name+'.json')
    job=dict(id=name,priority='P2',reserve_mib=cap,cwd=str(d.b),argv=['env','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True','bash',str(d.b/'d1127/run.sh'),a,mode,str(cap)],requires_file=None,pace_file=None,reference_seconds=None)
    if not path.exists():d.submit(job)
    elif mode=='measure' and not (d.q/'active'/path.name).exists() and not (d.q/'receipts'/path.name).exists() and json.loads(path.read_text())['reserve_mib']>cap:
        temp=path.with_suffix('.new');temp.write_text(json.dumps(job));temp.replace(path)
    return d.q/'receipts'/(name+'.json')

def arm(a,limit):
    assert d.wait(d.b/a/'smoke/done.json')==dict(epoch=2,updates=4)
    assert d.wait(ticket(a,'measure',limit))['returncode']==0
    peak=d.read(d.b/a/'measure/capacity.json')['peak_MiB']
    cap=math.ceil((peak+max(640,peak*.1))/128)*128
    ticket(a,'train',cap)
    d.record(d.b/a,dict(stage='AutoDL_training_ticket',budget_MiB=cap,measured_peak_MiB=peak))
    d.follow(a)

if __name__=='__main__':
    arm_name=sys.argv[1];root=d.b/arm_name
    lock=(root/'night28.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for k in ('KSelect','KRandom'):
        assert d.wait(d.b/k/'school_resume.json')['updates']==12339
        assert not (d.q/'active'/f'know512-{k}-train.json').exists()
    arm(arm_name,11264 if arm_name=='D1024-1L' else 9216)
