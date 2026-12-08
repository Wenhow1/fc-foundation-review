"""Submit the bounded four-arm pilot to the existing queue and report aggregates."""
import fcntl,json,math,os,subprocess,sys,time
from pathlib import Path
import numpy as np
FC=Path('/root/autodl-tmp/fc');base=FC/'runs/meeting1124_shallow';q=FC/'queue'
sys.path.insert(0,str(q));from submit import submit
arms=('L1','L2','L1relu','L1reluProfile')
def read(p):return json.loads(p.read_text())
def write(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def state(stage,**details):write(base/'status.json',dict(stage=stage,**details))
def waitjob(job):
    receipt=q/'receipts'/(job+'.json')
    while not receipt.exists():time.sleep(5)
    if read(receipt)['returncode']:raise RuntimeError(job+' failed')
def job(a,mode,cap):
    ident=f'meeting1124-shallow-{a}-{mode}'
    submit(dict(id=ident,priority='P2',reserve_mib=cap+1536,cwd=str(base),argv=['bash',str(base/'code/run.sh'),a,mode,str(cap)],requires_file=None,pace_file=None,reference_seconds=None))
    return ident
def main():
    os.umask(0o077)
    lock=(base/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for a in arms:
        if not (base/a/'smoke/done.json').exists():
            state('CPU epoch boundary check',arm=a)
            with (base/'logs'/(a+'.smoke.log')).open('a') as log:
                for _ in range(2):subprocess.run(['bash',str(base/'code/run.sh'),a,'smoke'],stdout=log,stderr=subprocess.STDOUT,check=True)
    caps={}
    for a in arms:
        state('GPU footprint',arm=a)
        waitjob(job(a,'measure',12032))
        peak=read(base/a/'measure/capacity.json')['peak_MiB']
        caps[a]=math.ceil((peak+max(1024,.2*peak))/128)*128
    jobs=[job(a,'train',caps[a]) for a in arms];state('submitted',tickets=jobs,cap_MiB=caps)
    for j in jobs:waitjob(j)
    records={a:read(base/a/'train/done.json') for a in arms}
    rng=np.random.default_rng(11);ix=rng.integers(32,size=(10000,32));paired={}
    for a,b in [('L2','L1'),('L1relu','L1'),('L1reluProfile','L1relu')]:
        delta=np.load(base/b/'train/e20.private.npy')-np.load(base/a/'train/e20.private.npy')
        paired[a+' minus '+b]=dict(MSE_reduction=float(delta.mean()),CI95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
    write(base/'report.json',dict(arms=records,paired=paired));state('complete')
if __name__=='__main__':
    try:main()
    except Exception as exc:state('error',message=str(exc));raise
