"""A single detached bounded queue. On worker failure retain evidence, stop admitting jobs."""
import time, subprocess, sys, os, fcntl
from pathlib import Path
from gps_capacity_queue import CARDS,gpu_state
from gps_stability_run import read
from concurrent.futures import ThreadPoolExecutor
p=sys.executable
worker='scripts/gps_stability_run.py'
jobs=[(s,n) for n in (11,12,13) for s in ('S1','S2')]
def work(arg):
    s,n,e=arg;d=Path(f'jobs/{s}_{n}')
    with (d/f'probe_{e}.log').open('a') as fd:
        subprocess.run([p,'-u',worker,'probe',s,str(n),str(e)],stdout=fd,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
def main():
    lock=open('scheduler.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    subprocess.run([p,worker,'inputs'],check=True)
    pending=list(jobs);active={}
    while pending or active:
        for key,(proc,card) in list(active.items()):
            rc=proc.poll()
            if rc is None:continue
            if rc:raise RuntimeError(f'{key} exited {rc}')
            del active[key]
        for _ in range(len(pending)):
            s,n=pending[0];d=Path(f'jobs/{s}_{n}');d.mkdir(parents=True,exist_ok=True)
            if (d/'epochs.json').exists() and len(read(d/'epochs.json'))==20:
                pending.pop(0);continue
            for card in sorted(CARDS,key=lambda x:sum(c==x for _,c in active.values())):
                free,own,used=gpu_state(card);count=sum(c==card for _,c in active.values())
                # Measured 3150 MiB including epoch-end validation. Budget 3200 per run plus 850 free.
                if free<4050 or max(count*3200,used)+3200>10500 or count>=3 or own>=6:continue
                with (d/'train.log').open('a') as fd:
                    proc=subprocess.Popen([p,'-u',worker,'train',s,str(n)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=card),stdout=fd,stderr=subprocess.STDOUT)
                active[s,n]=(proc,card);pending.pop(0);print('admitted',s,n,card,flush=True);break
            else:break
        if pending or active:time.sleep(10)
    # Limit high-dimensional ABIDE extraction/logistic fits to one process at a time.
    for e in (10,20):
        for s,n in jobs:work((s,n,e))
    subprocess.run([p,'scripts/gps_stability_report.py'],check=True)
if __name__=='__main__':main()
