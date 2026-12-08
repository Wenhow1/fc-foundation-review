"""AutoDL weekend scheduler. All measurements are largest-pair, batch-16 formal updates."""
from pathlib import Path
import fcntl,json,math,os,subprocess,time
D=Path(__file__).resolve().parent;J=D.parent/'task7-j'
from weekend11 import JOBS as W11, J4_PRIORITY, T15, TG1_TASK15, ID17, ABCD19, eligible as eligible11, train_entry
from mask20 import ARMS as MASK20
from task21 import JOBS as TASK21
from task22 import registry as task22
from task22.fm14 import registry as fm14
from continuation13 import refresh as refresh_continuation
from stability14 import JOBS as S14, refresh as refresh_stability
budget_limit=30*1024
jobs=['D0','P2plain-B','P1a05-B']+['lambda'+x+'-B' for x in ('0','0.000001','0.00001','0.0001')]+['J5-B','P2d-B','N1','FB','center-B','P0-C','zero-C','P2plain-C','P1a05-C','P2d-C','center-C','J4','K1','P3-B']
jobs += [f'{arm}-C-s{seed}' for arm in ('P2plain','P2d','center') for seed in (12,13)]
jobs += ['F1b','F1c','fusion','E1','E3']
jobs[:0]=J4_PRIORITY
jobs.extend(j for j in W11 if j not in J4_PRIORITY)
jobs.extend(j for j in task22.JOBS if j not in (*task22.CAP25,task22.ALLV))
jobs.extend(fm14.JOBS)
jobs.extend(task22.CAP25)
jobs.append(task22.ALLV)
def read(p):return json.loads(p.read_text())
def write(p,r):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(r));t.replace(p)
def store(j):return Path('/root/task9-weekend') if j.startswith('lambda') or j in ('P1a05-B','J5-B') else D/'jobs'
def path(j):return J/'D0' if j=='D0' else (D.parent/'task7-k'/j) if j in ('J4','K1','F1b','F1c') else store(j)/j
def event(j,phase,**kw):
    policy='任务单 22' if j in (*task22.JOBS,*fm14.JOBS) else '任务单 21' if j in TASK21 else '任务单 20' if j in MASK20 else '任务单 19' if j in ABCD19 else '任务单 17' if j in ID17 else '任务单 14' if j in S14 else '按 12-04 预定处理'
    with (D/'events.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),job=j,phase=phase,policy=policy,**kw),ensure_ascii=False)+'\n')
def eligible(j):
    if j in task22.JOBS:return task22.eligible(j)
    if j in fm14.JOBS:return fm14.eligible(j)
    if j in W11:return eligible11(j) and (path(j)/'smoke/restore-verified.json').is_file()
    if j in ('N1','FB'):
        arms=('P2plain-B','P1a05-B',*(x for x in jobs if x.startswith('lambda')))
        first_complete=all(any((path(x)/f).is_file() for f in ('train/done.json','train/pilot.json','train/status.json','failed.json')) for x in arms)
        return first_complete and (path(j)/'smoke/restore-verified.json').is_file()
    if (j.endswith('-C') or '-C-s' in j or j in ('P2d-B','center-B')) and not (path(j)/'smoke/restore-verified.json').exists():return False
    if j in ('fusion','E1','E3'):
        # Do not fill a future mandatory slot or start work that cannot realistically finish before freeze.
        if time.time()>1796616000-{'fusion':6,'E1':24,'E3':6}[j]*3600:return False
        if not (path(j)/'smoke/done.json').exists():return False
        for top in ('P1a05-B','P2plain-B','P2d-B','J4','K1'):
            if not any((path(top)/s).exists() for s in ('train/done.json','failed.json','train/status.json')):return False
        for top in ('P2plain','P1a05','P2d','center'):
            if decision(top)=='advance' and not any((path(top+'-C')/s).exists() for s in ('train/done.json','failed.json','train/status.json')):return False
        return True
    if '-C-s' in j:
        p=D/(j.split('-s')[0]+'-decision.json');return p.exists() and read(p)['decision']=='upgrade'
    if j in ('J4','K1','F1b','F1c'):return (path(j)/'smoke/done.json').exists()
    if j=='P3-B':
        checks=D.parent/'task8-review'
        return read(checks/'P3-gate.json')['input_hidden_invariant'] and read(checks/'P3-trained.json')['epoch']>=2
    if j=='J5-B':return (path(j)/'smoke/done.json').exists()
    if j=='P2d-B':return (D/'lambda-choice.json').exists()
    if j=='center-B':
        return decision('P2plain')=='fail' and (D/'rms.json').exists() and read(D/'rms.json')['mean_explains']
    if j.endswith('-C'):
        arm=j.split('-')[0]
        if arm in ('P0','zero'):return any(decision(x)=='advance' for x in ('P2plain','P1a05','P2d','center'))
        return decision(arm)=='advance'
    return True
def decision(arm):
    p=D/(arm+'-screen.json');return read(p)['decision'] if p.exists() else None
def choose():
    if (D/'lambda-choice.json').exists():return
    p=[path(j)/'train/pilot.json' for j in jobs if j.startswith('lambda')]
    if all(x.exists() for x in p):
        records=[read(x) for x in p];good=[x for x in records if max(x['ratios'].values())<.3]
        val=min(good,key=lambda x:(x['mse'],x['lam'])) if good else max(records,key=lambda x:x['lam'])
        write(D/'lambda-choice.json',{'lambda':val['lam'],'eligible':len(good)});event('P2d-B','lambda_selected',lam=val['lam'])
def main():
    lock=(D/'dispatch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={}
    class Adopt:
        def __init__(self,pid,j,m):self.pid=pid;self.job=j;self.mode=m;self.returncode=None
        def poll(self):
            proc=Path('/proc')/str(self.pid)
            if proc.exists() and self.job.encode() in (proc/'cmdline').read_bytes():return None
            folder=path(self.job)/self.mode
            self.returncode=0 if any((folder/f).exists() for f in ('done.json','pilot.json','peak.json')) else 1
            return self.returncode
    if (D/'queue.json').exists():
        active={j:(Adopt(pid,j,m),m,b) for j,(pid,m,b) in read(D/'queue.json')['active'].items()}
    while True:
        choose()
        refresh_continuation()
        refresh_stability()
        for j,(proc,mode,budget) in list(active.items()):
            if proc.poll() is None:
                if j in fm14.JOBS and mode=='train':
                    measured=path(j)/'measure/peak.json'
                    if measured.exists():
                        registered=math.ceil(read(measured)['peak_reserved']/2**20*1.25)+1536
                        if registered>budget:active[j]=(proc,mode,registered)
                continue
            status='failed' if proc.returncode else 'complete'
            event(j,mode+'_'+status,code=proc.returncode)
            if proc.returncode:write(path(j)/'failed.json',dict(mode=mode,code=proc.returncode))
            del active[j]
        # Reserve the registered R1 budget even between samples until its lane is terminal.
        lane=read(J/'R1-lane.json')
        other=lane.get('budget',4491) if lane['phase'] in ('measure','train','waiting_capacity') else 0
        for j in jobs:
            folder=path(j);peak=folder/'measure/peak.json'
            owner=folder/'execution-host.json'
            if owner.is_file() and read(owner).get('host')=='school':continue
            probe_only=j==task22.ALLV and not peak.exists() and task22.allviews_measure_ready()
            if j in active or any(p.exists() for p in [folder/'failed.json',folder/'train/done.json',folder/'train/pilot.json',folder/'train/status.json']) or not (probe_only or eligible(j)):continue
            if j=='P3-B' and peak.exists():continue
            if j in (*S14,*T15,*TG1_TASK15) and len(active)+(other>0)>=4:continue
            mode='train' if peak.exists() else 'measure'
            if mode=='measure' and any(a[1]=='measure' for a in active.values()):continue
            if mode=='measure':
                budget=12288 if j==task22.ALLV else 8192
            else:
                budget=math.ceil(read(peak)['peak_reserved']/2**20*1.25)+1536
            used=other+sum(x[2] for x in active.values())
            free,temp=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,temperature.gpu','--format=csv,noheader,nounits','-i','0'],text=True).strip().split(','))
            if mode=='measure' and (j=='ID1a' or j in ID17):
                # Bound this short measurement by the currently available registered budget.
                budget=min(budget,budget_limit-used,free-2048)
                if budget<6144:continue
            if used+budget>budget_limit or free<budget+2048 or temp>=80:continue
            folder.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',V2_GPU_BUDGET_MIB=str(budget),TASK9_STORE=str(store(j)),CUBLAS_WORKSPACE_CONFIG=':4096:8')
            with (folder/(mode+'.log')).open('a') as f:
                entry='task22/fm14/paired_fit.py' if j in fm14.JOBS else 'task22/train22.py' if j in task22.JOBS else train_entry(j) if j in W11 else {'F1b':'../task7-k/finetune.py','F1c':'../task7-k/finetune.py','N1':'../task10a/network.py','FB':'../task10a/fusion.py'}.get(j)
                p=subprocess.Popen(['bash',str(D/'run.sh'),entry or ('extra.py' if j in ('D0','J4','K1') else 'fourth.py' if j=='E1' else 'optional.py' if j in ('fusion','E3') else 'entry.py'),j,mode],env=env,stdout=f,stderr=subprocess.STDOUT)
            active[j]=(p,mode,budget);event(j,mode+'_started',pid=p.pid,budget=budget)
        write(D/'queue.json',{'time':time.time(),'active':{j:[p.pid,m,b] for j,(p,m,b) in active.items()},'order':jobs,'other_reserved':other})
        time.sleep(8)
if __name__=='__main__':main()
