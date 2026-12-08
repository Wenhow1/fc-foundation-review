"""CPU cross-epoch checks for conditional arms using the same entry and frozen masks."""
import os,sys,json,time,subprocess,fcntl
from pathlib import Path
D=Path(__file__).resolve().parent
from weekend11 import JOBS as W11, J4_JOBS, T15, eligible as eligible11, train_entry
from stability14 import JOBS as S14
from dispatch import jobs,path,read,decision
lock=(D/'preflight.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def allowed(j):
 if j in S14 or j in J4_JOBS or j in T15:return True
 if j in W11:return eligible11(j)
 if j=='P2d-B':return (D/'lambda-choice.json').exists()
 if j=='center-B':return decision('P2plain')=='fail' and (D/'rms.json').exists() and read(D/'rms.json')['mean_explains']
 if j in ('P0-C','zero-C'):return any(decision(a)=='advance' for a in ('P2plain','P1a05','P2d','center'))
 if '-C-s' in j:
    p=D/(j.split('-s')[0]+'-decision.json');return p.exists() and read(p)['decision']=='upgrade'
 return j.endswith('-C') and decision(j.split('-')[0])=='advance'
while True:
 for j in sorted(jobs,key=lambda name: (name not in T15, name not in J4_JOBS, name not in S14, name!='ID1a')):
    if not allowed(j):continue
    p=path(j);sm=p/'smoke'
    if (sm/'restore-verified.json').exists() or (p/'failed.json').exists():continue
    p.mkdir(parents=True,exist_ok=True);env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TASK9_STORE=str(p.parent))
    try:
        for e in (1,2):
            with (p/'smoke.log').open('a') as f:subprocess.run(['bash',str(D/'run.sh'),train_entry(j) if j in W11 else 'entry.py',j,'smoke'],env=dict(env,THROUGH=str(e)),check=True,stdout=f,stderr=subprocess.STDOUT)
        import torch
        for name in ('epoch_001','epoch_002','best','last'):
            st=torch.load(sm/(name+'.pt'),map_location='cpu',mmap=True,weights_only=False)
            assert st['config'].get('task11',st['config'].get('task9'))==j and 'optimizer' in st
        assert st['epoch']==2
        (sm/'restore-verified.json').write_text('{"epoch":2}')
    except Exception as e:(p/'failed.json').write_text(json.dumps(dict(mode='cpu-gate',reason=str(e),policy='按 12-04 预定处理')))
 time.sleep(60)
