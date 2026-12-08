"""Gate the existing AutoDL scheduler tickets on checked receipts and disk budgets."""
import hashlib
import json
import fcntl
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

B=Path('/root/autodl-tmp/fc/runs/arch25')
Q=B.parents[1]/'queue'
D=B/'follow30'
sys.path.insert(0,str(Q))
from submit import submit

def read(p):return json.loads(p.read_text())
def marker(name,details):
    path=D/(name+'.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(details));tmp.replace(path)
def waitfile(path):
    while not path.is_file():time.sleep(15)
    return read(path)
def receipt(name):
    r=waitfile(Q/'receipts'/(name+'.json'))
    if r['returncode']!=0:raise RuntimeError(f'{name} failed: {r["returncode"]}')
def space(required_gib):
    while shutil.disk_usage(B).free < required_gib*2**30:
        marker('disk-wait',{'required_GiB':required_gib,'available_GiB':shutil.disk_usage(B).free/2**30})
        time.sleep(60)
def check_k(arm):
    d=B/arm/'train';record=read(B/arm/'school_resume.json')
    assert record['epoch']==3 and record['updates']==12339
    for name in ('last.pt','epoch_003.pt'):
        assert hashlib.sha256((d/name).read_bytes()).hexdigest()==record['sha256']
    assert read(d/'metadata.json')['updates']==12339
    scratch=d/'steps_04.jsonl'
    if scratch.exists() and not (D/(arm+'-original-partial04.jsonl')).exists():
        shutil.copy2(scratch,D/(arm+'-original-partial04.jsonl'))
def ticket(arm,mode,budget,gate):
    name='follow30-'+arm+'-'+mode
    run=D/'run.sh' if arm=='M3' else B/'know512/run.sh'
    submit(dict(id=name,priority='P4',reserve_mib=budget,cwd=str(B),argv=['bash',str(run),arm,mode,str(budget)],
                requires_file=str(D/(gate+'.json')),pace_file=None,reference_seconds=None))
    return name
def probe(arm):
    # New per-arm feature caches stay on the same instance. Score CSVs and reports
    # are written by the standard readout to their usual data-disk locations.
    path=B/'private'/arm
    if not path.exists():
        cache=Path('/root/fc-rebuildable-readouts')/arm
        cache.mkdir(mode=0o700,parents=True,exist_ok=True)
        path.symlink_to(cache,target_is_directory=True)
    for script in ('readout.sh','sites_full.sh'):
        subprocess.run(['bash',str(B/'code'/script),arm],check=True)
    assert len(read(B/'reports'/('allmetrics-'+arm+'.json')))==11
    marker(arm+'-finished',{'epoch':20,'updates':82260})
def main():
    lock=(D/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    arms=('KSelect','KRandom')
    for arm in arms:check_k(arm)
    measure=ticket('M3','measure',10240,'bench-complete')
    k_jobs={arm:ticket(arm,'train',9600,arm+'-ready') for arm in arms}
    assert waitfile(B/'M3/smoke/done.json')==dict(epoch=2,updates=4)
    assert read(B/'M3/checks.json')['cells']==26
    benchmark_name='d1127-throughput-e2-resume'
    benchmark=waitfile(Q/'receipts'/(benchmark_name+'.json'))
    # Throughput is diagnostic. Its exit status is recorded, while M3 keeps
    # its own mandatory numerical checks, capacity measurement and disk guard.
    marker('throughput-outcome',dict(job=benchmark_name,returncode=benchmark['returncode'],
                                     log=str(Q/'logs'/(benchmark_name+'.log'))))
    space(5)
    marker('bench-complete',{'cpu_smoke':True,'benchmark_returncode':benchmark['returncode']})
    receipt(measure)
    peak=read(B/'M3/measure/capacity.json')['peak_MiB']
    import math
    train=ticket('M3','train',math.ceil((peak*1.2+512)/128)*128,'bench-complete')
    receipt(train)
    assert read(B/'M3/train/done.json')==dict(epoch=20,updates=82260)
    with ThreadPoolExecutor(max_workers=1) as cpu:
        pending=[cpu.submit(probe,'M3')]
        for arm in arms:
            space(5)
            check_k(arm)
            marker(arm+'-ready',{'machine':'AutoDL','start_from_epoch':3,'reserve_mib':9600})
            receipt(k_jobs[arm])
            assert read(B/arm/'train/done.json')==dict(epoch=20,updates=82260)
            pending.append(cpu.submit(probe,arm))
        for future in pending:future.result()
    marker('complete',{'arms':['M3',*arms]})
if __name__=='__main__':main()
