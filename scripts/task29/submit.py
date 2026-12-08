"""Atomic shared-job submission. No shell interpolation; command is an argument vector."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

ROOT=Path('/root/autodl-tmp/fc/queue')
def submit(job,root=ROOT):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}',job['id']):raise ValueError('invalid id')
    if job['priority'] not in ('P1','P2','P3','P4') or job['reserve_mib']<=0:raise ValueError('invalid reservation')
    if not Path(job['cwd']).is_absolute() or not job['argv']:raise ValueError('missing cwd or argv')
    d=root/'jobs';d.mkdir(parents=True,exist_ok=True)
    path=d/(job['id']+'.json')
    with tempfile.NamedTemporaryFile(mode='w',dir=d,delete=False) as f:
        tmp=Path(f.name);json.dump(job,f);f.flush();os.fsync(f.fileno())
    try:
        try:os.link(tmp,path)
        except FileExistsError:
            if json.loads(path.read_text())!=job:raise ValueError('conflicting existing job '+job['id'])
    finally:tmp.unlink()
    return path
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--id',required=True);p.add_argument('--priority',choices=['P2'],required=True)
    p.add_argument('--reserve-mib',type=int,required=True);p.add_argument('--cwd',required=True);p.add_argument('--requires-file')
    p.add_argument('--reference-seconds',type=float);p.add_argument('--pace-file');p.add_argument('argv',nargs=argparse.REMAINDER)
    j=vars(p.parse_args())
    if j['argv'][:1]==['--']:j['argv']=j['argv'][1:]
    print(submit(j))
