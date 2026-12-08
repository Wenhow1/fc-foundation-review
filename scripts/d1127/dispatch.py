"""Persist CPU smoke gates, AutoDL reservation and the school placement handoff."""
import fcntl,json,math,os,subprocess,sys,time
from pathlib import Path
b=Path('/root/autodl-tmp/fc/runs/arch25')
q=b.parents[1]/'queue'
sys.path.insert(0,str(q))
from submit import submit
def read(p):return json.loads(p.read_text())
def wait(p):
    while not p.is_file():time.sleep(10)
    return read(p)
def record(d,data):
    p=d/'placement.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(time=time.strftime('%F %T %z'),**data)));tmp.replace(p)
def job(a,mode,budget):
    name=f'd1127-{a}-{mode}'
    submit(dict(id=name,priority='P2',reserve_mib=budget if (a,mode)==('D1024-2L','measure') else budget+1536,cwd=str(b),argv=['bash',str(b/'d1127/run.sh'),a,mode,str(budget)],requires_file=None,pace_file=None,reference_seconds=None))
    return q/'receipts'/(name+'.json')
def follow(a):
    d=b/a
    while not (d/'train/done.json').exists():
        p=d/'train/epochs.json'
        if p.is_file():
            h=read(p)['history'];sec=h[-1]['seconds']
            record(d,dict(stage='training',epoch=len(h),epoch_seconds=sec,remaining_hours=(20-len(h))*sec/3600,over_24h=20*sec>86400))
        time.sleep(30)
    assert read(d/'train/done.json')['updates']==82260
    for script in ('readout.sh','sites_full.sh'):
        subprocess.run(['bash',str(b/'code'/script),a],check=True)
    record(d,dict(stage='frozen_readouts_complete'))
def main():
    lock=(b/'d1127/dispatch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for a in ('D1024-2L','D1024-1L','D512-2L'):
        d=b/a
        assert wait(d/'smoke/done.json')=={'epoch':2,'updates':4}
        assert (d/'checks.json').is_file()
        if a=='D512-2L':
            record(d,dict(stage='reserved_school_GPU0_after_recovery'));continue
        cap=12288 if a=='D1024-2L' else 20000
        r=job(a,'measure',cap);record(d,dict(stage='waiting_measurement',reserve_MiB=cap if a=='D1024-2L' else cap+1536))
        assert wait(r)['returncode']==0
        peak=read(d/'measure/capacity.json')['peak_MiB']
        cap=math.ceil((peak*1.2+512)/128)*128
        if a=='D1024-1L' and peak<=10240:
            record(d,dict(stage='reserved_school_GPU1_after_recovery',capacity_peak_MiB=peak));continue
        job(a,'train',cap)
        record(d,dict(stage='AutoDL_training_ticket',budget_MiB=cap,peak_MiB=peak))
        subprocess.Popen([sys.executable,__file__,'follow',a])
if __name__=='__main__':
    if len(sys.argv)>1:follow(sys.argv[2])
    else:main()
