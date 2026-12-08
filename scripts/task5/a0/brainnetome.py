"""Audit the verified 2-mm volumetric Brainnetome release without changing compartment combinations."""
from pathlib import Path
import hashlib,os,sys,json,csv
import numpy as np
b=Path('/root/autodl-tmp/fc/runs/arch25');out=b/'task5/a0';repo=b/'slots45/repo';os.chdir(repo)
sys.path[:0]=[str(repo/'scripts'/v) for v in ('multiscale26','multiview23','')]
from build import support,OLD
from multiscale_views import Volume,get_ledgers,sha
p=Path('/dev/shm/fc-a0-assets/BN246.nii.gz')
assert hashlib.md5(p.read_bytes()).hexdigest()=='bf977f4c190e298b85b950101b1fe3be'
v=Volume.load(p);assert len(np.unique(v.data[v.data>0]))==246
ref=b/'slots45/d45ref';ho=Volume.load(b/'slots116/ref/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz')
with np.load(ref/'geometry.npz') as z:g=dict(z)
tables=get_ledgers(g);rs=[]
for cell in sorted(json.loads((OLD/'matrices/index.json').read_text())):
    coverage=[];lost=[]
    for i,(r,pts,w,ix) in enumerate(support(cell,g,tables,ref,ref,b/'slots116/ref/own'),1):
        f=np.average(v.sample(pts)>0,weights=w) if len(pts) else 0.
        coverage.append(f);t=getattr(r,'tissue','unknown')
        if t not in ('cortex','subcortex','cerebellum','brainstem'):t='unknown'
        if len(pts) and np.average(ho.sample(pts)==8,weights=w)>=.5:t='brainstem'
        if f==0:lost.append((i,getattr(r,'label','unresolved'),t))
    row=dict(target='BN246',cell=cell,mean=np.mean(coverage),zero=len(lost),roi=len(coverage),zero_rows='|'.join(f'{i}:{l}' for i,l,t in lost))
    for t in ('cortex','subcortex','cerebellum','brainstem','unknown'):row[t]=sum(i[2]==t for i in lost)
    rs.append(row)
def merge(name,extra,key):
    p=out/name
    with p.open() as f:old=list(csv.DictReader(f))
    old=[r for r in old if r[key]!='BN246']
    with p.with_suffix('.new').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(old[0]),lineterminator='\n');w.writeheader();w.writerows(old+extra)
    p.with_suffix('.new').replace(p)
assert len(rs)==26
merge('candidate_cells.csv',rs,'target')
merge('candidate_means.csv',[dict(target='BN246',mean=np.mean([r['mean'] for r in rs]),zero=sum(r['zero'] for r in rs))],'target')
merge('inventory.csv',[dict(name='BN246',domain='whole',regions=246,mm='2/2/2',file=p.name,sha256=sha(p))],'name')
(out/'bn.done').write_text(sha(p))
