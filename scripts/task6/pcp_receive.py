"""Stream public PCP files into the school cache; keep participant filenames off disk on the relay."""
import csv,itertools,json,os,sys
from pathlib import Path
os.umask(0o077)
root=Path(__file__).resolve().parent
ids=json.loads((root/'recipe20/roster.json').read_text())
with open('/data/data_repo/FC_dataset/ABIDE/meta/Phenotypic_V1_0b_preprocessed1.csv',encoding='utf-8-sig') as f:
    meta={int(r['SUB_ID']):r['FILE_ID'] for r in csv.DictReader(f)}
jobs=[]
for p,s,i in itertools.product(('cpac','ccs','dparsf','niak'),('filt_global','filt_noglobal','nofilt_global','nofilt_noglobal'),range(len(ids))):
    dst=root/'pcp_series'/p/s/f'{i}.1D'
    if not dst.is_file():
        jobs.append((p,s,meta[int(ids[i])],dst))
print(json.dumps([j[:3] for j in jobs]),flush=True)
for _ in jobs:
    line=sys.stdin.buffer.readline()
    if not line:break
    i,n=map(int,line.split())
    assert 0<=i<len(jobs) and 0<=n<10000000
    if n:
        b=sys.stdin.buffer.read(n)
        if len(b)!=n:raise EOFError()
        dst=jobs[i][3];dst.parent.mkdir(exist_ok=True,parents=True)
        tmp=dst.with_suffix('.tmp');tmp.write_bytes(b);tmp.replace(dst)
