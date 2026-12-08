"""Submit to the existing GPU scheduler, two concurrent jobs including other arms."""
import json, math, shutil, sys, time
from pathlib import Path
b=Path('/root/autodl-tmp/fc/runs/arch25')
d=b/'tonight01'; q=b.parents[1]/'queue'; sys.path.insert(0,str(q))
from submit import submit
def read(p):return json.loads(p.read_text())
def write(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v));tmp.replace(p)
def ticket(arm,mode,budget):
    key=f'tonight01-{arm}-{mode}'
    path=q/'receipts'/(key+'.json')
    if path.exists():
        if read(path)['returncode']!=0:raise RuntimeError(key+' failed')
        return True
    if not (q/'jobs'/(key+'.json')).exists():
        live={p.stem for p in (q/'active').glob('*.json')}
        for p in (q/'jobs').glob('tonight01-*.json'):
            if not (q/'receipts'/p.name).exists():live.add(p.stem)
        if len(live)>=2:return False
        if shutil.disk_usage(b).free<3*2**30:return False
        if mode=='train':
            # Separate disk for new weights, leaving the existing data disk to KRandom.
            spool=Path('/root/fc-tonight01')/arm
            if shutil.disk_usage('/root').free<4*2**30:return False
            spool.mkdir(parents=True,exist_ok=True)
            if not (b/arm/'train').exists():(b/arm/'train').symlink_to(spool,target_is_directory=True)
        submit(dict(id=key,priority='P3',reserve_mib=budget,cwd=str(b),argv=['bash',str(d/'run.sh'),arm,mode,str(budget)],requires_file=None,pace_file=None,reference_seconds=None))
    return False
arms=['M3-seed12','M3-seed13','D512-E21']
while True:
    states={}
    for arm in arms:
        if not ticket(arm,'measure',10240):states[arm]='awaiting capacity measurement';continue
        peak=read(b/arm/'measure/capacity.json')['peak_MiB']
        budget=math.ceil((peak*1.2+512)/128)*128
        states[arm]='done' if ticket(arm,'train',budget) else 'awaiting or running training'
    write(d/'dispatch.json',states)
    if all(v=='done' for v in states.values()):break
    time.sleep(20)
