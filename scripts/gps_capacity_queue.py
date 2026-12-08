"""One bounded server queue; do not launch a second scheduler on the same directory."""
import fcntl
import itertools
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from gps_capacity_run import ARMS, V1, atomic_json, make_model, parameter_counts, published, read, report_errors, sha

WORK=Path('jobs')
CARDS=('GPU-8524fa8f-e912-9e1b-1e81-65be799c90f7','GPU-7ac39891-108b-f897-b92f-cd51e5392bab')
SCRIPT=Path('scripts/gps_capacity_run.py')


def job(arm,l,w,h=4,s=11,lr=.001):
    d=WORK/f'L{l}_W{w}_H{h}_s{s}'
    if lr!=.001:d=d.with_name(d.name+'_diagnostic')
    d.mkdir(exist_ok=True,parents=True)
    cfg={'arm':arm,'layers':l,'width':w,'heads':h,'seed':s,'lr':lr}
    if (d/'config.json').exists():assert read(d/'config.json')==cfg
    else:atomic_json(d/'config.json',cfg)
    return d


def gpu_state(card):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    free=next(int(s.split(',')[1]) for s in rows.splitlines() if s.split(',')[0]==card)
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
    own=0;used=0
    for line in rows.splitlines():
        uid,pid,size=line.split(',')
        if uid!=card:continue
        try:
            if Path('/proc',pid.strip()).stat().st_uid==os.getuid():
                own+=1;used+=int(size)
        except FileNotFoundError:pass
    return free,own,used


def start(mode,d,gpu=None):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=CARDS[gpu] if gpu is not None else '')
    with (d/(mode+'.log')).open('a') as log:
        return subprocess.Popen([sys.executable,'-u',str(SCRIPT),mode,str(d)],env=env,stdout=log,stderr=subprocess.STDOUT)


def measure(d):
    if (d/'capacity.json').exists():return
    # Measure separately from our training pool; cap includes CUDA context and 1 GiB headroom.
    while True:
        for i,c in enumerate(CARDS):
            free,own,used=gpu_state(c)
            if free>=5500 and used<=5500:
                rc=start('preflight',d,i).wait()
                if rc:raise RuntimeError(f'{d} capacity check failed; inspect preflight.log')
                return
        time.sleep(20)


def stage(dirs):
    pending=list(dirs);active={};score_jobs={}
    for d in pending:
        if not (d/'score.json').exists():measure(d)
    while pending or active or score_jobs:
        for d,(p,slot) in list(active.items()):
            rc=p.poll()
            if rc is None:continue
            del active[d]
            if rc:
                if read(d/'config.json')['width']==256 and (d/'diverged.json').exists():continue
                raise RuntimeError(f'{d} training exited {rc}; see its log')
            assert (d/'epoch_010.pt').exists()
        for d,p in list(score_jobs.items()):
            rc=p.poll()
            if rc is None:continue
            del score_jobs[d]
            if rc:raise RuntimeError(f'{d} scoring exited {rc}')
        for d in pending.copy():
            if (d/'score.json').exists() or (d/'diverged.json').exists():
                pending.remove(d);continue
            if (d/'epoch_010.pt').exists() and d not in active:
                if d not in score_jobs and len(score_jobs)<2:score_jobs[d]=start('score',d)
                continue
            if d in active:continue
            peak=read(d/'capacity.json')
            need=math.ceil(max(peak['process_MiB'],peak['reserved_MiB']+850)*1.20+256)
            for i,card in sorted(enumerate(CARDS),key=lambda q:sum(slot==q[0] for _,slot in active.values())):
                free,existing,used=gpu_state(card)
                # Six total is the measured ceiling on small configurations. Reserve measured
                # requirements of every active job even while its allocator is warming up.
                same=[j for j,(_,slot) in active.items() if slot==i]
                reservations=sum(math.ceil(max((p:=read(j/'capacity.json'))['process_MiB'],p['reserved_MiB']+850)*1.20+256) for j in same)
                if max(existing,len(same))>=6 or free<need+1400 or max(used,reservations)+need>9900:continue
                active[d]=(start('train',d,i),i);break
        if active or pending or score_jobs:time.sleep(15)


def baseline(d,arm,hcp):
    from gps_baseline_v1 import model_for
    import torch
    for x,y in zip(make_model(read(d/'config.json'),arm).parameters(),model_for(arm).parameters()):
        torch.testing.assert_close(x,y,atol=0,rtol=0)
    data=np.load(V1/'hcp_errors.private.npy')
    compare=data[:,:,[0,1,2+ARMS.index(arm)],:]
    report_errors(d,compare,compare[:,:,2,:],[int(k) for k in hcp['atlas']])
    for scan_idx in (0,1):
        assert abs(read(d/'score.json')['overall']['E'][scan_idx]-hcp['overall']['E_percent'][arm][scan_idx])<1e-9
    p=V1/(arm+'.log');birth=float(subprocess.check_output(['stat','-c','%W',p],text=True))
    elapsed=(V1/arm/'epoch_010.pt').stat().st_mtime-birth
    info={'counts':parameter_counts(make_model(read(d/'config.json'),arm)), 'elapsed_s':elapsed if birth>0 and elapsed>0 else None,
          'timing_evidence':'launch log birth to epoch10 checkpoint','process_MiB':1020,'memory_evidence':'instruction 1 observed nvidia-smi sample, not peak',
          'allocated_MiB':None,'reserved_MiB':None,'reuse_sha256':sha(V1/arm/'epoch_010.pt')}
    atomic_json(d/'train.json',info)
    probes=read(V1/'aggregate/abide.json')
    atomic_json(d/'abide.json',{a:all_scores[arm+'_10'] for a,all_scores in probes.items()})


def choose(dirs,near):
    eligible=[d for d in dirs if (d/'score.json').exists() and read(d/'config.json')['lr']==.001]
    scores={d:read(d/'score.json')['overall']['E'][1] for d in eligible}
    top=max(scores.values())
    short=[d for d in eligible if (top-scores[d]<.5 if near else scores[d]==top)]
    def order(d):
        c=read(d/'config.json')
        return (read(d/'train.json')['counts']['total'],-scores[d],c['layers'],c['width'],[4,2,8].index(c['heads']))
    return min(short,key=order)


def main():
    lock=open('scheduler.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not Path('published.json').exists():time.sleep(15)
    arm,hcp=published()
    grid=[job(arm,l,w) for l,w in itertools.product((1,2,3),(32,64,128,256))]
    base=job(arm,2,32);baseline(base,arm,hcp)
    stage(grid)
    top=read(choose(grid,False)/'config.json')
    heads=[job(arm,top['layers'],top['width'],h) for h in (2,8)]
    stage(heads)
    winner=choose(grid+heads,True);c=read(winner/'config.json')
    atomic_json(Path('choice.json'),{'selected':c,'id':winner.name,'published':read(Path('published.json'))})
    confirmations=[job(arm,c['layers'],c['width'],c['heads'],s) for s in (12,13)]
    stage(confirmations)
    diagnostic=[]
    for d in grid+heads+confirmations:
        if (d/'diverged.json').exists():
            f=read(d/'config.json');diagnostic.append(job(arm,f['layers'],256,f['heads'],f['seed'],.0005))
    stage(diagnostic)
    completed=[d for d in grid+heads+confirmations+diagnostic if (d/'score.json').exists()]
    pending=[d for d in completed if not (d/'abide.json').exists()]
    from concurrent.futures import ThreadPoolExecutor
    def reference(d):
        if start('probe',d).wait():raise RuntimeError(f'{d} ABIDE probe failed')
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(reference,pending))
    results={}
    for d in completed:
        results[d.name]={k:read(d/(k+'.json')) for k in ('config','train','score','abide')}
    failed={d.name:read(d/'diverged.json') for d in grid+heads+confirmations+diagnostic if (d/'diverged.json').exists()}
    raw={a:x['raw_10']['AUROC'] for a,x in read(V1/'aggregate/abide.json').items()}
    atomic_json(Path('results.json'),{'raw_pearson_reference':raw,'choice':read(Path('choice.json')),'runs':results,'divergences':failed})


if __name__=='__main__':main()
