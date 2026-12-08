"""Restart only our current CPU cell if task 28 needs memory; folds are atomic."""
import fcntl,json,os,resource,subprocess,sys,time
from pathlib import Path
base=Path(__file__).resolve().parents[1]
def avail():
    return int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))/1024**2
def pressure():
    return float(Path('/proc/pressure/memory').read_text().splitlines()[1].split()[1].split('=')[1])
def state(**v):
    p=base/'status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v));tmp.replace(p)
def limit():
    resource.setrlimit(resource.RLIMIT_AS,(10*2**30,10*2**30))
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
lock=(base/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for t in ('sz_cobre','sz_ucla','sz_pooled','adhd','asd','summary'):
    while True:
        if avail()<24 or pressure()>1:
            state(task=t,state='waiting_for_memory');time.sleep(20);continue
        state(task=t,state='running')
        p=subprocess.Popen([sys.executable,str(base/'code/school.py'),t],preexec_fn=limit)
        yielded=False
        while p.poll() is None:
            time.sleep(3)
            if p.poll() is None and (avail()<16 or pressure()>3):
                p.terminate();p.wait();yielded=True
                print(t,'released memory',flush=True);break
        if yielded:continue
        if p.returncode:
            state(task=t,state='failed',exit=p.returncode);sys.exit(p.returncode)
        break
state(state='complete',folds=50)
