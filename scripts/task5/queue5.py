"""Gate each new job on checks, disk headroom and the two-job limit."""
import json,shutil,sys,subprocess,time,math,os,fcntl
from pathlib import Path
b=Path('/root/autodl-tmp/fc/runs/arch25');d=b/'task5';q=b.parents[1]/'queue';sys.path.insert(0,str(q))
from submit import submit
B=[f'Mask75-seed{s}' for s in (11,12,13)]
C=[f'{a}-seed{s}' for a in ('KFull','KSelect','KRandom') for s in (12,13)]
def read(p):return json.loads(p.read_text())
def put(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v));tmp.replace(p)
def ready(arm):
    a=b/arm;a.mkdir(exist_ok=True)
    rec=d/(arm+'-smoke.json')
    if rec.exists():return
    ram=Path('/dev/shm/fc-task5-smoke')/arm;ram.mkdir(exist_ok=True,parents=True)
    if not (a/'smoke').exists():(a/'smoke').symlink_to(ram,target_is_directory=True)
    with (d/(arm+'-checks.log')).open('a') as out:
        for mode in ['leak','smoke','smoke']:
            subprocess.run(['bash',str(d/'run.sh'),arm,mode],check=True,stdout=out,stderr=subprocess.STDOUT)
    assert read(a/'smoke/done.json')==dict(epoch=2,updates=4)
    put(rec,dict(epoch=2,updates=4,entry='run.sh smoke',cells=26))
def admit(arm,mode,mib):
    tag=f'task5-{arm}-{mode}';receipt=q/'receipts'/(tag+'.json')
    if receipt.exists():
        if read(receipt)['returncode']!=0:raise RuntimeError(tag+' failed')
        return 'complete'
    if (q/'jobs'/(tag+'.json')).exists():return 'submitted'
    active={p.stem for p in (q/'active').glob('*.json')}
    active.update(p.stem for p in (q/'jobs').glob('task5-*.json') if not (q/'receipts'/p.name).exists())
    if len(active)>=2:return 'waiting for GPU slot'
    if shutil.disk_usage(b).free<3*2**30:return 'waiting for data disk'
    if mode=='train':
        # Seven full-size snapshots cover four milestone epochs, best, last and atomic write.
        reference=b/('M3' if arm.startswith('Mask75') else arm.split('-')[0])/'train/epoch_020.pt'
        need=7*reference.stat().st_size+128*2**20
        dest=b/arm/'train'
        if not dest.exists():
            if shutil.disk_usage(b).free-3*2**30 < need:
                remaining_epochs=20-len(list((b/"D512-E21/train").glob("epoch_*.pt")))
                extra=max(0,remaining_epochs)*(b/"M3/train/epoch_020.pt").stat().st_size
                if shutil.disk_usage('/root').free-2*2**30-extra < need:return 'waiting for checkpoint space'
                path=Path('/root/fc-task5-checkpoints')/arm;path.mkdir(parents=True,exist_ok=True);dest.symlink_to(path,target_is_directory=True)
            else:dest.mkdir()
    submit(dict(id=tag,priority='P3',reserve_mib=mib,cwd=str(b),argv=['bash',str(d/'run.sh'),arm,mode,str(mib)],requires_file=None,pace_file=None,reference_seconds=None))
    return 'submitted'
def main():
    os.umask(0o077)
    lock=(d/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for arm in B:
        if (d/(arm+"-school-claim.json")).exists():
            put(d/"dispatch.json",dict(arm=arm,state="assigned to school"))
            continue
        ready(arm)
        while True:
            if not all((b/'reports'/('allmetrics-M3-seed'+str(s)+'.json')).is_file() for s in [12,13]):stage='waiting for 25% readouts'
            elif arm in C and not all((b/a/'train/done.json').is_file() for a in B):stage='waiting for three 75% runs'
            else:
                stage=admit(arm,'measure',10240)
                if stage=='complete':
                    peak=read(b/arm/'measure/capacity.json')['peak_MiB'];stage=admit(arm,'train',math.ceil((peak*1.2+512)/128)*128)
                    if stage in ('submitted','complete'):break
            put(d/'dispatch.json',dict(arm=arm,state=stage));time.sleep(20)
        put(d/'dispatch.json',dict(arm=arm,state=stage))
if __name__=='__main__':main()
