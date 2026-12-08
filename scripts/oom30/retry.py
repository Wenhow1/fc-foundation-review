"""Separate 25-person OOM cohort; outputs are preprocessing and QC only."""
import concurrent.futures as cf
import csv
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch
from guard import BASE,ROOT,G,read,write,proc_stamp,cgroup,reserve,alive,available

sys.path.insert(0,str(BASE/'code'))
import prep_only_1127 as prep
w=prep.w
S=ROOT/'status.json'

def now():return time.strftime('%F %T %z')
def emit(stage,**kw):write(S,dict(time=now(),stage=stage,**kw))
def phase(name,budget=0):
    write(ROOT/'admission.json',dict(pid=os.getpid(),start=proc_stamp(os.getpid()),phase=name,budget=budget))
def size(row):
    anat,vox,frames=w.scan_size(row)
    return vox*frames,anat,frames

def worker(person,budget,kind):
    row=next(x for x in w.eligible() if x['person']==person)
    assert person in read(ROOT/'private/roster.json')
    folder=prep.PRIVATE/person
    reserve(budget,kind)
    start=time.monotonic()
    run=subprocess.run
    def command(args,*a,**kw):
        if args[0]=='bwrap':
            args=list(args)
            for key,new,val in [('--nthreads','--nprocs','3'),('--omp-nthreads','--omp-nthreads','2'),('--mem_mb','--mem-mb',str((budget-3)*1024))]:
                idx=args.index(key);args[idx:idx+2]=[new,val]
            for name in ('OMP_NUM_THREADS','ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'):
                args[args.index(name)+1]='2'
            args.insert(args.index('--output-spaces'),'--low-mem')
            args=['/usr/bin/time','-v','-o',str(folder/'oom30-time.txt'),*args]
        return run(args,*a,**kw)
    with patch.object(subprocess,'run',command):
        if kind=='pilot':
            # A previously interrupted Nipype work tree would miss the peak of
            # cached stages. Keep it intact and measure the full pilot separately.
            pilot_parent=ROOT/'private/pilot'
            pilot=pilot_parent/person
            pilot.mkdir(mode=0o700,parents=True,exist_ok=True)
            with patch.object(prep,'PRIVATE',pilot_parent):
                prep.one(person)
                prep.verify(row)
            new=pilot/'derivatives';old=folder/'derivatives'
            previous=folder/'pre-pilot30-derivatives'
            if not old.is_symlink():
                if old.exists():
                    if previous.exists():raise RuntimeError('unexpected prior derivative backup')
                    old.rename(previous)
                old.symlink_to(new,target_is_directory=True)
            assert old.resolve()==new.resolve()
            (folder/'workflow.ok').touch()
            receipt=prep.verify(row)
            w.dump(folder/prep.RECEIPT,receipt)
        else:
            prep.one(person)
    prep.verify(row)
    peakfile=cgroup(os.getpid())/'memory.peak'
    peak=int(peakfile.read_text()) if peakfile.is_file() else 0
    rss=None
    for line in (folder/'oom30-time.txt').read_text().splitlines():
        if 'Maximum resident set size' in line:rss=int(line.split(':')[-1])*1024
    assert peak>0 or rss
    write(folder/'oom30-resource.json',dict(peak_bytes=peak,max_rss_bytes=rss,seconds=time.monotonic()-start,
          budget_GiB=budget,FC='待核',nprocs=3,omp_nthreads=2,mem_mb=(budget-3)*1024))

def launch(person,budget,kind,slot):
    folder=prep.PRIVATE/person;dest=folder/'oom30-resource.json'
    if dest.exists() and (folder/prep.RECEIPT).exists():return read(dest)
    token=read(ROOT/'private/roster.json').index(person)
    unit=f'fc-oom30-{kind}-{token}-{int(time.time())}.scope'
    start=time.time()
    cmd=['systemd-run','--user','--scope','--quiet','--slice=app.slice','--unit',unit,'-p',f'MemoryMax={budget}G','-p','MemorySwapMax=0',
         'nice','-n','15','ionice','-c','3','taskset','-c',f'{24+3*slot}-{26+3*slot}',sys.executable,__file__,'one',person,str(budget),kind]
    with (folder/'oom30-worker.log').open('a') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'FMR_BUDGET_GIB':str(budget)})
        rc=proc.wait()
    if rc or not dest.exists():
        write(folder/'oom30-retry-review.json',dict(exit=rc,budget_GiB=budget,time=now(),seconds=time.time()-start))
        return None
    return read(dest)

def main():
    lk=(ROOT/'coordinator.lock').open('a');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows={r['person']:r for r in w.eligible()};assert len(rows)==686
    reviews=set()
    for path in prep.PRIVATE.glob('*/prep_review.json'):
        record=read(path)
        stamp=record.get('time')
        if isinstance(stamp,(int,float)):
            stamp=time.strftime('%Y-%m-%d',time.localtime(stamp))
        if isinstance(stamp,str) and stamp.startswith('2026-11-27') and record.get('exit_code')==1:
            reviews.add(path.parent.name)
    assert len(reviews)==25 and reviews<=rows.keys()
    people=sorted(reviews,key=lambda p:(size(rows[p]),p),reverse=True)
    roster=ROOT/'private/roster.json';roster.parent.mkdir(exist_ok=True,mode=0o700)
    if roster.exists():assert read(roster)==people
    else:write(roster,people)
    pilot_budget=32
    phase('drain');emit('waiting for previously active ordinary workers',n=25,pilot_GiB=pilot_budget,largest_BOLD_samples=size(rows[people[0]])[0])
    try:
        # Newly launched ordinary workers block at reserve() before fMRIPrep.
        # Wait only for pre-existing heavy scopes, not for waiting wrapper processes.
        while True:
            units=subprocess.check_output(['systemctl','--user','list-units','--no-legend','--plain','--state=active,activating','abide2-fmr-*.scope'],text=True)
            names={line.split()[0] for line in units.splitlines() if line.strip()}
            waiting=set()
            for path in (ROOT/'admissions').glob('*.json'):
                x=read(path)
                if alive(x) and x['stage']=='waiting':waiting.add(Path(x['group']).name)
            if not names-waiting and available()>=(pilot_budget+8)*G:break
            time.sleep(10)
        phase('pilot');emit('largest scan pilot',budget_GiB=pilot_budget,nproc=3,omp=2,time_source='whole cgroup peak and GNU time')
        result=launch(people[0],pilot_budget,'pilot',0)
        if not result:raise RuntimeError('largest pilot failed; no cohort budget released')
        peak=result['peak_bytes']
        if not peak:raise RuntimeError('process RSS available but whole-scope peak missing; no cohort budget released')
        budget=math.ceil(peak/G*1.2)
        total=int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemTotal:')).split()[1])*1024/G
        limit=max(1,min(4,math.floor((total-8-13)/budget)))
        write(ROOT/'calibration.json',dict(peak_GiB=peak/G,seconds=result['seconds'],budget_GiB=budget,
              multiplier=1.2,max_retry_workers=limit,host_reserve_GiB=8,ordinary_lane_GiB=13))
        phase('mixed',budget)
        # One worker per fixed CPU lane, consume the roster once without duplicating the pilot.
        def lane(slot):
            return [launch(person,budget,'retry',slot) is not None for person in people[1+slot::limit]]
        emit('calibrated retry queue',remaining=24,**read(ROOT/'calibration.json'))
        with cf.ThreadPoolExecutor(max_workers=limit) as pool:finished=sum(sum(seq) for seq in pool.map(lane,range(limit)))
        emit('cohort finished',success=1+finished,review=24-finished)
    except Exception as err:
        emit('needs review',reason=str(err));raise
    finally:phase('finished')

if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)>1:worker(sys.argv[2],int(sys.argv[3]),sys.argv[4])
    else:main()
