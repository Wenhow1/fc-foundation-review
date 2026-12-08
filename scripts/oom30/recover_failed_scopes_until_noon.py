"""Release only proven dead fMRIPrep process pools from the existing ordinary queue until noon."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time

BASE=Path('/data2/project-user/neurostorm_2d/fc_foundation/abide2_fmriprep_admission')
PRIVATE=BASE/'v21_0_1/private'
OUTPUT=BASE/'oom30/recovery1203.jsonl'
END=dt.datetime(2026,12,3,12,tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
ALLOWED={'python','python3','fmriprep','bwrap'}


def cmd(*args):
    return subprocess.check_output(['systemctl','--user',*args],text=True)


def evidence(unit):
    description=cmd('show',unit,'-p','Description','--value').split()
    if str(BASE/'oom30/design_pool.py') not in description or '--one' not in description:return
    person=description[description.index('--one')+1]
    if not person.startswith('sub-') or not person[4:].isdigit():return
    folder=PRIVATE/person
    log=folder/'participant.log'
    if (folder/'prep_receipt.json').exists() or not log.is_file() or time.time()-log.stat().st_mtime<3600:return
    with log.open('rb') as f:
        f.seek(max(0,log.stat().st_size-16384))
        tail=f.read()
    if b'BrokenProcessPool' not in tail or b'terminated abruptly' not in tail:return
    cg=Path('/sys/fs/cgroup'+cmd('show',unit,'-p','ControlGroup','--value').strip())
    events=dict(x.split() for x in (cg/'memory.events').read_text().splitlines())
    if int(events['oom_kill'])==0:return
    stamp=[]
    for pid in (cg/'cgroup.procs').read_text().split():
        proc=Path('/proc')/pid
        comm=(proc/'comm').read_text().strip()
        if proc.stat().st_uid!=os.getuid() or comm not in ALLOWED:return
        if comm=='fmriprep' and Path(os.readlink(proc/'fd/2'))!=log:return
        stamp.append((pid,comm,(proc/'stat').read_text().split(') ',1)[1].split()[19]))
    if sum(c=='fmriprep' for _,c,_ in stamp)!=1:return
    return sorted(stamp),log.stat().st_mtime_ns,int(events['oom_kill'])


def check():
    listed=cmd('list-units','--state=active','--plain','--no-legend','abide2-fmr-*.scope')
    for line in listed.splitlines():
        unit=line.split()[0]
        try:
            first=evidence(unit)
            if not first:continue
            time.sleep(2)
            if evidence(unit)!=first:continue
            result=subprocess.run(['systemctl','--user','stop',unit],capture_output=True)
            with OUTPUT.open('a') as f:
                f.write(json.dumps(dict(unit=unit,checked=time.time(),scope_oom_kills=first[2],
                                        log_last_ns=first[1],exit=result.returncode))+'\n')
        except (FileNotFoundError,ProcessLookupError,subprocess.CalledProcessError):
            continue


if __name__=='__main__':
    os.umask(0o077)
    while time.time()<END:
        check()
        time.sleep(min(300,max(0,END-time.time())))
