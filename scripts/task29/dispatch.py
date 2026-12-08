import fcntl
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from pipeline import Q,RUN,OPS,read,put,tick
from scale_queue import memory

def live_process(record):
    try:return Path('/proc',str(record['pid']),'stat').read_text().split()[21]==record['boot_start']
    except (OSError,IndexError):return False
def disk_gate(free_bytes, latch, receipt):
    if free_bytes < 3 * 2**30:
        latch.touch(exist_ok=True)
        return True
    if latch.exists():
        if not receipt.is_file():
            return True
        completed = read(receipt)
        if not (completed.get('files',0)>0 and completed.get('released_file_bytes',0)>0):
            return True
        latch.unlink()
    return False

def main():
    os.umask(0o077)
    for d in ['jobs','locks','active','logs','receipts']: (Q/d).mkdir(parents=True,exist_ok=True)
    lock=(Q/'scheduler.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    refs_path=Q/'pace_references.json';refs=read(refs_path) if refs_path.exists() else {}
    last_spawn=0;phase_error=None
    while True:
        try:stage=tick();phase_error=None
        except Exception as exc:
            import traceback
            msg=traceback.format_exc()
            if msg!=phase_error:print(msg,flush=True)
            phase_error=msg;stage='workflow_error'
        jobs={p.stem:read(p) for p in (Q/'jobs').glob('*.json')}
        finished={p.stem:read(p)['returncode'] for p in (Q/'receipts').glob('*.json')}
        active={}
        for p in (Q/'active').glob('*.json'):
            rec=read(p)
            if p.stem not in finished and live_process(rec):active[p.stem]=rec
        free,total,usage=memory()
        slack=free-512-sum(max(0,jobs[k]['reserve_mib']-usage.get(r['pid'],0)) for k,r in active.items())
        slow={}
        for k in active:
            j=jobs[k];p=j.get('pace_file')
            if not p or not Path(p).is_file():continue
            s=float(read(Path(p))['seconds'])
            if not math.isfinite(s) or s<=0:continue
            if k not in refs:
                refs[k]=j.get('reference_seconds') or s;put(refs_path,refs)
            if s>1.30*refs[k]:slow[k]=s/refs[k]
        pending=sorted((k for k in jobs if k not in finished and k not in active),
                       key=lambda k:(jobs[k]['priority'],k.startswith('t29-confirm-') and k.endswith('-random'),(Q/'jobs'/(k+'.json')).stat().st_mtime_ns,k))
        disk_free=shutil.disk_usage(Q).free
        paused=disk_gate(disk_free,Q/'disk_pause',Q.parent/'runs/task30/reports/task30-school-archive-cleanup.json')
        for k in pending:
            if paused:break
            j=jobs[k]
            if time.monotonic()-last_spawn<10:break
            if j['priority']=='P4' and any(jobs[a]['priority']<'P4' for a in active.keys() | set(pending)):
                continue
            if j['reserve_mib']>slack or (j.get('requires_file') and not Path(j['requires_file']).is_file()):continue
            if any(jobs[a]['priority']<=j['priority'] for a in slow):continue
            subprocess.Popen([sys.executable,str(OPS/'job_runner.py'),k],start_new_session=True)
            last_spawn=time.monotonic();break
        put(Q/'state.json',dict(time=datetime.now().astimezone().isoformat(),pid=os.getpid(),phase=stage,pending=pending,active=active,finished=finished,
            disk_free_bytes=disk_free,disk_start_paused=paused,memory_free_MiB=free,admissible_MiB=slack,slowdown=slow,phase_error=phase_error))
        time.sleep(5)
if __name__=='__main__':main()
