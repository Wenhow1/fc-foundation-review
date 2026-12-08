"""Separate school-card backlog; own PID, registered memory and temperature checked each iteration."""
import os,sys,time,json,math,fcntl,subprocess
from pathlib import Path
D=Path(__file__).resolve().parent;J=D.parent/'task7-j';T=D.parent/'task7-stable';K=D.parent/'task7-k'
sys.path.insert(0,str(T))
from fullwidth_school_guard import card_state,can_admit
card=int(sys.argv[1]);lock=(D/f'secondary{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def write(stage,**kw):
 p=D/f'secondary{card}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(time=time.time(),stage=stage,backups=backups,**kw)));tmp.replace(p)
def run(name,cmd,budget,env):
 while True:
    write('waiting_capacity',job=name,budget=budget)
    while True:
        st=card_state(card)
        if st['temperature_c']<80 and can_admit(st,budget):break
        time.sleep(30)
    write('running',job=name,budget=budget)
    with (D/(name+'.log')).open('a') as log:
        p=subprocess.Popen(cmd,env=dict(os.environ,**env,CUDA_VISIBLE_DEVICES=str(card),V2_GPU_BUDGET_MIB=str(budget)),stdout=log,stderr=subprocess.STDOUT)
        hot=None
        while p.poll() is None:
            time.sleep(10);st=card_state(card,p.pid)
            hot=(hot or time.monotonic()) if st['temperature_c']>85 else None
            if not can_admit(st,budget) or (hot and time.monotonic()-hot>300):
                p.terminate();p.wait();break
        else:return p.returncode
def terminal(folder):return any((folder/x).exists() for x in ('done.json','status.json'))
def decision(tag):
 p=D/(tag+'-decision.json')
 if p.exists():return json.loads(p.read_text())
 return None
def notify(job,status):
 with (D/f'events-{card}.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),job=job,phase=status,policy='按 12-04 预定处理'),ensure_ascii=False)+'\n')
r='R1' if card==0 else 'R2'
pre=T/'train/design-region-v1/design-clean/stable/seed-11/tanh'/('pretrain-1L-b16-w0.1' if card==0 else 'full-4L-b16-w0.1')
backups = ['P2plain-B-s12', 'C2-s12', 'J4-s12'] if card == 0 else ['P1a05-B-s12', 'TV-B', 'K1-s12']
f1 = 'F1b' if card == 0 else 'F1c'
replicas = [r+'-12', r+'-13']
jobs = replicas + [backups[0], f1] + backups[1:]
write('waiting_T0', first=pre.name, next=jobs)
while not terminal(pre):
    time.sleep(30)

def execute(tag):
    if tag == f1:
        return run(tag, [sys.executable, '-Bu', str(K/'finetune.py'),tag,'train'],8192,
                   dict(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    if tag in replicas:
        env = dict(J_VARIANT=r, TASK9_SEED=tag.split('-')[-1])
        prefix = ['bash', str(J/'replica-entry.sh')]
        for epoch in (1,2):
            if subprocess.call(prefix+['smoke',str(epoch)],env=dict(os.environ,**env,CUDA_VISIBLE_DEVICES='')):
                return 1
        peak_path=J/tag/'measure-residual-v2/peak.json'
    else:
        env = {}
        if subprocess.call(['bash',str(D/'school_gate.sh'),tag]):
            return 1
        profile=tag.startswith(('P2plain','P1a05'))
        entry='../task10/temporal.py' if tag=='TV-B' else 'c2_replica.py' if tag=='C2-s12' else 'entry.py' if profile else 'extra.py'
        prefix=['bash',str(D/'school_profile.sh'),entry,tag]
        peak_path=(D/'jobs' if profile or tag in ('C2-s12','TV-B') else K)/tag/'measure/peak.json'
    if not peak_path.is_file():
        notify(tag,'measure')
        rc=run(tag,prefix+['measure'],8192,env)
        if rc:return rc
    budget=math.ceil(json.loads(peak_path.read_text())['peak_reserved']*1.25/2**20)+1536
    notify(tag,'train')
    return run(tag,prefix+['train'],budget,env)

while True:
    pending=[j for j in jobs if not (D/(j+'-terminal.json')).is_file()]
    if not pending:break
    decision_r=decision(r)
    ready=[j for j in pending if j not in replicas or decision_r is not None]
    if not ready:
        write('waiting_R_decision',next=pending)
        time.sleep(30)
        continue
    job=ready[0]
    if job in replicas and not decision_r['replicate']:
        result='skipped_by_registered_rule'
    else:
        notify(job,'dispatch')
        try:
            result='complete' if execute(job)==0 else 'failed'
        except Exception as exc:
            print(job,repr(exc),flush=True)
            result='failed'
    receipt=D/(job+'-terminal.json')
    tmp=receipt.with_suffix('.tmp');tmp.write_text(json.dumps(dict(job=job,result=result,time=time.time())));tmp.replace(receipt)
    notify(job,result)
write('terminal',next=[])
