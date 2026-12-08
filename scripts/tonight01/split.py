"""Manifest-only split. Read the ABCD identifier columns, never the imaging arrays."""
import csv,hashlib,json,os
from collections import Counter,defaultdict
from pathlib import Path
import h5py
import numpy as np
os.umask(0o077)
fc=Path('/root/autodl-tmp/fc');out=fc/'runs/arch25/tonight01';private=out/'private'
private.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text())
def order(k):return hashlib.sha256(('task4-split|11|'+str(k)).encode()).digest()
def save(p,value):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,sort_keys=True));tmp.replace(p)
old=load(fc/'data/coordinate_v2_task17/revision-6ibr87eg/index.private.json')
assert len(old)==4330
hold=set();head={}
for task,sites in [('asd',{'YALE','UM_1'}),('adhd',{'OHSU','NI'}),('sz_pooled',{'COBRE'})]:
    rows=load(fc/('runs/task30/private/'+task+'.json'))
    for r in rows:
        key=r['key'];side='test' if r['site'] in sites else 'head'
        head[key]=side
        if side=='test':hold.add(key)
counts=defaultdict(Counter);manifest=[]
for r in old:
    ds=r['dataset'];key=ds+'/'+r['id'];side=r['split']
    dest=('excluded_'+side if key in hold else 'extra_COBRE_'+side if ds=='COBRE' else side)
    counts[ds][dest]+=1
    if key in head:counts[ds][head[key]]+=1
    manifest.append((key,dest,head.get(key)))
assert len({r[0] for r in manifest})==4330
assert sum(c['excluded_train'] for c in counts.values())==388
assert sum(c['excluded_validation'] for c in counts.values())==26
assert len(hold)==414 and counts['COBRE']['extra_COBRE_train']==8 and counts['COBRE']['train']==0
with h5py.File(str(fc/'data/ABCD9092.mat')) as f:
    fam=f['FamilyID'][...].ravel(); sites=f['SiteID'][...].ravel()
    ids=[np.asarray(f[ref][...],dtype='<u2').tobytes().decode('utf-16-le').strip('\x00 \t\r\n') for ref in f['SubjectID'][...].ravel()]
assert len(set(ids))==len(ids)==9092 and np.isfinite(sites).all() and (sites>0).all()
groups=defaultdict(list);pending=[]
for i,v in enumerate(fam):
    if not np.isfinite(v) or v<=0:pending.append(i)
    else:groups[int(v)].append(i)
assert len(pending)==1
wanted=Counter(int(sites[i]) for ix in groups.values() for i in ix)
target={k:round(.05*v) for k,v in wanted.items()}
valid=set();actual=Counter()
for k in sorted(groups,key=lambda k:(-len(groups[k]),order(k))):
    cc=Counter(int(sites[i]) for i in groups[k])
    gain=sum((target[s]-actual[s])**2-(target[s]-actual[s]-v)**2 for s,v in cc.items())
    if gain>0:valid.add(k);actual.update(cc)
for k,ix in groups.items():
    side='validation' if k in valid else 'train'
    for i in ix:manifest.append((ids[i],side,None));counts['ABCD'][side]+=1
for i in pending:manifest.append((ids[i],'family_pending',None));counts['ABCD']['family_pending']+=1
save(private/'split.json',manifest)
for ds,n in [('ABIDE-II',210),('HCP-Aging',73),('ADHD-200',216)]:counts[ds]['sealed_registered']=n
with (out/'population.csv').open('w') as f:
    w=csv.writer(f);fields=['train','validation','excluded_train','excluded_validation','extra_COBRE_train','head','test','sealed_registered','family_pending']
    w.writerow(['dataset']+fields)
    for ds,c in sorted(counts.items()):w.writerow([ds]+[c[k] for k in fields])
save(out/'split_summary.json',dict(ABCD_sites=len(target),family_groups=len(groups),pending=len(pending),validation_site_target=target,validation_site_actual=actual,roster_sha256=hashlib.sha256((private/'split.json').read_bytes()).hexdigest()))
