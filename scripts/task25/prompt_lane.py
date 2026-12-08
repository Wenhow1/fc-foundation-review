"""Resume only signed BrainGFM prompt jobs, yielding to the primary Y tickets."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from statistics import median

Q=Path(__file__).resolve().parents[1]
root=Q/'task25/private/brain-gfm'
receipt=Q/'task25/prompt-lane.json'
def read(p):
    return json.loads(p.read_text())

def save(state):
    tmp=receipt.with_suffix('.tmp')
    tmp.write_text(json.dumps(state))
    tmp.replace(receipt)

def windows(tag):
    """Seconds per 50 updates, excluding epoch boundaries and irregular endpoints."""
    files=sorted((Q/'jobs'/tag/'train').glob('probe-*.json'))
    rows=[]
    for a,b in zip(files,files[1:]):
        i,j=(int(p.stem.split('-')[1]) for p in (a,b))
        if j-i==50 and (i-1)//233==(j-1)//233:
            rows.append((a.stat().st_mtime,b.stat().st_mtime))
    return rows

def child(device):
    os.environ['GFM_PROMPT_DEVICE']=device
    if device=='cuda':
        os.environ['CUDA_VISIBLE_DEVICES']='0'
        import torch
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction(3.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    from brain_gfm import g,run
    dev,ext,index,_=g.cohorts()
    for task,endpoints in [('asd',['asd']),('adhd',['adhd','nyu']),('ucla',['ucla'])]:
        if all((Q/'task25'/f'brain-gfm-external-{name}-prompt.json').exists() for name in endpoints):
            continue
        print(task,device,flush=True)
        run(task,'prompt',dev,ext,index)

def supervise():
    prior=read(receipt) if receipt.exists() else {}
    baseline=prior.get('baseline',{})
    blocked=set(prior.get('blocked',[]))
    paced=set(prior.get('paced',[]))
    if os.environ.get('GFM_INITIAL_PACED'):
        paced.add(os.environ['GFM_INITIAL_PACED'])
    lean=set(prior.get('lean',[]))
    if os.environ.get('GFM_INITIAL_LEAN'):
        lean.add(os.environ['GFM_INITIAL_LEAN'])
    paced_since=0
    suspended=False
    process=None
    device=None
    started=0
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while True:
            if process and process.poll() is not None:
                if process.returncode==0:
                    save(dict(state='complete',time=time.time()))
                    return
                if device=='cpu':
                    raise RuntimeError('CPU prompt fallback failed; inspect prompt-worker.log')
                blocked.add(tag)
                process=None
            tag=next((s for s in ('Y0-noYale25','Y1-noYaleABCD25') if not any(
                (Q/'jobs'/s/k).exists() for k in ('train/done.json','task25-failure.json'))),'post-Y')
            if tag=='Y1-noYaleABCD25' and 'Y0-noYale25' in paced:
                paced.add(tag)
                if 'Y0-noYale25' in lean:lean.add(tag)
            samples=windows(tag)
            if tag not in baseline and len(samples)>=2:
                baseline[tag]=median(b-a for a,b in samples[-5:])
            q=read(Q/'queue.json')
            reserved=sum(a[2] for a in q['active'].values())+q.get('other_reserved',0)
            primary=10*1024  # includes peak probe / reserved room for the Y and next FT tickets
            gpu_mem=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().strip())
            ok=reserved+primary+4096<=28*1024 and gpu_mem>=primary+2048 and 8*len(q['active'])+8+5+8+5<=30
            if tag!='post-Y':
                ok=ok and tag in baseline and (Q/'jobs'/tag/'train/progress.json').exists()
            else:
                # Later preregistered GPU workloads get first admission.
                ok=ok and not q['active'] and gpu_mem>=20*1024
            if process and device=='cuda' and tag in baseline:
                concurrent=[b-a for a,b in samples if a>=max(started,paced_since)]
                if len(concurrent)>=2 and min(concurrent[-2:])>1.05*baseline[tag]:
                    if tag in lean:
                        blocked.add(tag)
                    elif tag in paced:
                        lean.add(tag)
                        paced_since=time.time()
                    else:
                        paced.add(tag)
                        paced_since=time.time()
            desired='cuda' if ok and tag not in blocked else 'cpu'
            if process is None or desired!=device:
                if process:
                    if suspended:process.send_signal(signal.SIGCONT)
                    suspended=False
                    process.terminate()
                    process.wait()
                device=desired
                started=time.time()
                with (Q/'task25/prompt-worker.log').open('a') as out:
                    process=subprocess.Popen([sys.executable,'-u',__file__,device],stdout=out,stderr=subprocess.STDOUT)
            # Bursts at 20% duty isolate primary GPU training when saturation costs throughput.
            throttled=device=='cuda' and tag in paced
            if suspended:
                process.send_signal(signal.SIGCONT)
                suspended=False
            save(dict(state='running',paced=sorted(paced),lean=sorted(lean),duty=(.1 if tag in lean else .2) if throttled else 1.,device=device,pid=process.pid,primary=tag,started=started,
                      baseline=baseline,blocked=sorted(blocked),windows=samples[-5:],updated=time.time()))
            if throttled:
                time.sleep(.5 if tag in lean else 1)
                if process.poll() is None:
                    process.send_signal(signal.SIGSTOP)
                    suspended=True
            time.sleep(4.5 if throttled and tag in lean else 4)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]:child(sys.argv[1])
    else:supervise()
