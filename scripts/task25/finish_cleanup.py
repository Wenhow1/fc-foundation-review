import hashlib,json,re,os,shutil
from pathlib import Path
from collections import Counter
import torch
r=Path('/root/autodl-tmp/fc');q=r/'runs/task9';out=r/'ops/task25-1208'
plan=out/'delete-plan-batch3.json'
assert not plan.exists()
rows=[];held=[]
def sha(path):
    with path.open('rb') as h:
        digest=hashlib.sha256()
        for b in iter(lambda:h.read(4<<20),b''):digest.update(b)
        return digest.hexdigest()
def add(p,kind):
    s=p.stat()
    if p.is_symlink() or s.st_nlink!=1:
        held.append(str(p));return
    rows.append(dict(path=str(p),size=s.st_size,blocks=s.st_blocks*512,ino=s.st_ino,mtime=s.st_mtime_ns,sha256=sha(p),category=kind))
for root in (q/'head1207-common116',q/'head1207'):
    for p in root.glob('*-fits/*/*/fold*/inner*/*/epoch_*.pt'):
        d=p.parent
        if not all((d/f).exists() for f in ('done.private.json','last.pt','best.pt','curve.json')):continue
        epochs=sorted(d.glob('epoch_*.pt'))
        if p==epochs[-1] or p.name=='epoch_020.pt':continue
        add(p,'A3')
for tag in ('P0-C-s13','P1a05-C-s13','P0-C-s12-half'):
    d=q/'jobs'/tag/'train'
    if all(p.exists() for p in (d/'epoch_020.pt',d/'done.json',d/'last.pt',q/'eval'/tag/'complete.json')):add(d/'last.pt','A4')
plan.write_text(json.dumps(rows));(out/'held-batch3.json').write_text(json.dumps(held))
tot=Counter()
for row in rows:
    p=Path(row['path']);s=p.stat()
    assert (s.st_ino,s.st_mtime_ns,s.st_size)==(row['ino'],row['mtime'],row['size'])
    if row['category']=='A4':
        ck=torch.load(p,map_location='cpu',mmap=True,weights_only=False)
        assert ck['epoch']==20 and ck['optimizer']['state'] and ck['model']
        keep={k:v for k,v in ck.items() if k!='optimizer'}
        tmp=p.with_suffix('.task25.tmp')
        torch.save(keep,tmp)
        check=torch.load(tmp,map_location='cpu',mmap=True,weights_only=False)
        assert check.keys()==keep.keys() and check['model'].keys()==ck['model'].keys()
        assert all(torch.equal(v,check['model'][k]) for k,v in ck['model'].items())
        tmp.replace(p)
        released=row['blocks']-p.stat().st_blocks*512
    else:
        p.unlink();released=row['blocks']
    tot[row['category']]+=released
    with (out/'removed-batch3.jsonl').open('a') as h:print(json.dumps(dict(row,freed=released)),file=h)
(out/'cleanup3.json').write_text(json.dumps(dict(freed=tot,count=len(rows),held=len(held),after=shutil.disk_usage(r).free)))
