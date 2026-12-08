import hashlib,json
from pathlib import Path
NODES=(116,246,349,379,416)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def quadrant_assignment(keys,tune):
    q={}
    for cohort in ('A01','A02'):
        members=[i for i in tune if keys[i][0]==cohort]
        ordered=sorted(members,key=lambda i:hashlib.sha256('|'.join(('11','precheck',*keys[i],'fixed')).encode()).digest())
        q.update({str(i):j%4 for j,i in enumerate(ordered)})
    return q
