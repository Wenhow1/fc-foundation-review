"""Server-side 10 minute liveness and admission check. Dispatch stays with the owner."""
import fcntl,json,os,sys,subprocess,time
from pathlib import Path
D=Path(__file__).resolve().parent
school=sys.argv[1]=='school'
def read(p,default):
    try:return json.loads(p.read_bytes())
    except FileNotFoundError:return default
def locked(name):
    with (D/name).open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False
def start(args,name):
    with (D/name).open('ab') as log:
        subprocess.Popen(args,cwd=D,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
def check():
    now=time.time()
    dest=D/'card-watch.json'
    old=read(dest,{}).get('cards',{})
    query=['nvidia-smi','--format=csv,noheader,nounits']
    cards=subprocess.check_output(query+['--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu'],text=True)
    apps=subprocess.check_output(query+['--query-compute-apps=gpu_uuid,pid,used_memory'],text=True)
    result={}
    if not school:
        import dispatch as sched
        q=read(D/'queue.json',{})
        if not locked('dispatch.lock'):
            start([sys.executable,'-Bu',str(D/'dispatch.py')],'dispatch.log')
        if not locked('preflight.lock'):
            start(['bash',str(D/'run.sh'),'preflight.py'],'preflight.log')
        if not locked('task11-cpu.lock'):
            start([sys.executable,'-Bu',str(D/'readout11.py')],'readout11.log')
    for line in cards.splitlines():
        i,uuid,util,used,total,temp=[x.strip() for x in line.split(',')]
        apps_here=[]
        for ln in apps.splitlines():
            vals=[x.strip() for x in ln.split(',')]
            if vals[0]!=uuid:continue
            pid=int(vals[1])
            owner=subprocess.run(['ps','-o','user=','-p',str(pid)],capture_output=True,text=True).stdout.strip()
            apps_here.append(dict(pid=pid,owner=owner,memory_MiB=vals[2]))
        idle=old.get(i,{}).get('idle_since') or now if not apps_here else None
        if school:
            states=read(D/f'secondary{i}.json',{})
            plan=(['R1-12','R1-13','P2plain-B-s12','F1b','C2-s12','J4-s12'] if i=='0' else ['R2-12','R2-13','P1a05-B-s12','F1c','TV-B','K1-s12'])
            pending=[x for x in plan if not (D/(x+'-terminal.json')).exists()]
            owner_alive=locked(f'secondary{i}.lock')
            own_active=False
            for app in apps_here:
                proc=Path('/proc')/str(app['pid'])
                try:
                    args=(proc/'cmdline').read_bytes()
                    own_active|=proc.stat().st_uid==os.getuid() and (str(D.parent).encode() in args or any(job.encode() in args for job in pending))
                except (FileNotFoundError,PermissionError):pass
            if pending and not owner_alive and not own_active:
                start(['/home/project-user/neurostorm_2d/.venv/bin/python','-Bu',str(D/'school_extra.py'),i],f'secondary{i}.log')
            status='managed_by_school_gate' if pending else 'alert_queue_empty'
        else:
            pending=[]
            for job in sched.jobs:
                folder=sched.path(job)
                if any((folder/f).exists() for f in ('failed.json','train/done.json','train/status.json','train/pilot.json')):continue
                if job=='P3-B' and (folder/'measure/peak.json').exists():continue
                if job not in q.get('active',{}) and sched.eligible(job):pending.append(job)
            owner_alive=locked('dispatch.lock')
            status='active' if apps_here else 'ready_for_dispatch' if pending else 'alert_no_eligible_job'
            if idle and now-idle>=1200 and pending and now-q.get('time',0)>90 and owner_alive:
                # Stop only a verified project dispatcher with a stale heartbeat on an empty GPU.
                for proc in Path('/proc').glob('[0-9]*'):
                    try:
                        argv=(proc/'cmdline').read_bytes().split(b'\0')
                        if proc.stat().st_uid==os.getuid() and (proc/'cwd').resolve()==D and b'dispatch.py' in argv and proc.name!=str(os.getpid()):
                            os.kill(int(proc.name),15);break
                    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
                time.sleep(1)
                if not locked('dispatch.lock'):start([sys.executable,'-Bu',str(D/'dispatch.py')],'dispatch.log')
        result[i]=dict(util_pct=int(util),used_MiB=int(used),total_MiB=int(total),temperature_C=int(temp),processes=apps_here,idle_since=idle,eligible=pending,scheduler_alive=owner_alive,status=status)
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(time=now,cards=result)));tmp.replace(dest)
if __name__=='__main__':
    guard=(D/'card-watch.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:check()
        except Exception as e:print(type(e).__name__,str(e),flush=True)
        time.sleep(600)
