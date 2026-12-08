"""Compare standalone targets and ranked assemblies; register the final A whitelist."""
import json,os,csv,sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage
b=Path('/root/autodl-tmp/fc/runs/arch25');d=b/'task5/a0';src=Path('/dev/shm/fc-a0-assets')
repo=b/'slots45/repo';ref=b/'slots45/d45ref';os.chdir(repo)
sys.path[:0]=[str(repo/'scripts'/k) for k in ('multiscale26','multiview23','')]
from build import support,OLD
from multiscale_views import Volume,get_ledgers,sha
def read(n):
    with (d/n).open() as f:return list(csv.DictReader(f))
def write(n,rs):
    p=d/n;tmp=p.with_suffix('.tmp');f=tmp.open('w');w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n')
    w.writeheader();w.writerows(rs);f.close();tmp.replace(p)
assert (d/'bn.done').exists()
with np.load(ref/'geometry.npz') as z:geom=dict(z)
cells=sorted(json.loads((OLD/'matrices/index.json').read_text()));tables=get_ledgers(geom)
ho=Volume.load(b/'slots116/ref/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz')
rvol=Volume.load(src/'Sch100.nii.gz');shape=rvol.data.shape
def prob(n):
    i=nib.load(src/(n+'.img'));assert np.allclose(i.affine,rvol.affine);return np.asarray(i.dataobj).squeeze()
gm,wm,csf=map(prob,('gray','white','csf'));assert 0<gm.max()<=1
gray=(gm>=.5)&(gm>wm)&(gm>csf);ijk=np.indices(shape).reshape(3,-1).T;ptsgrid=nib.affines.apply_affine(rvol.affine,ijk)
im=nib.load(src/'dif64.nii.gz');data=np.asarray(im.dataobj);mx=data.max(axis=(0,1,2));assert (mx>0).all()
def thresholded(f):
    win=np.zeros(data.shape[:3],dtype=np.float32);labels=np.zeros(win.shape,dtype=np.int16)
    for j in range(64):
        a=data[...,j];use=(a>=f*mx[j])&(a>win);win[use]=a[use];labels[use]=j+1
    return Volume(labels,im.affine)
vols={'DiFuMo64-1pct':thresholded(.01),'DiFuMo64-5pct':thresholded(.05),'Shen268':Volume.load(ref/'shen268.nii.gz'),'AAL116':Volume.load(ref/'aal.nii.gz'),'AAL3':Volume.load(src/'AAL3.nii.gz')}
del data
extra={'DiFuMo64-1pct','DiFuMo64-5pct'}
raw=[r for r in read('candidate_cells.csv') if r['target'] not in extra]
inv=[r for r in read('inventory.csv') if r['name'] not in extra]
means=[r for r in read('candidate_means.csv') if r['target'] not in extra]
base=next(r for r in inv if r['name']=='DiFuMo64')
front=[r for r in read('front.csv') if r['target'] not in vols]
details=[r for r in read('front_cells.csv') if r['target'] not in vols]
sets={k:(f"front{r['rank']}-{r['fill']}") for r in front for k in [(r['target'],int(r['fill']))]}
for k,v in vols.items():
    ids=np.unique(v.data[v.data>0]);size=len(ids);v.data=np.where(v.data>0,np.searchsorted(ids,v.data)+1,0).astype('int16')
    grid=v.sample(ptsgrid).reshape(shape);nearest=ndimage.distance_transform_edt(~(gray&(grid>0)),return_distances=False,return_indices=True)
    fill=Volume(np.where(gray,grid[tuple(nearest)],0),rvol.affine)
    for j in (0,1):sets[k,j]=f'whole-{k}-{j}';(d/sets[k,j]).mkdir(exist_ok=True)
    per=[[],[]]
    for cell in cells:
        banks=[[],[]];meta=[]
        for i,(r,pts,w,ix) in enumerate(support(cell,geom,tables,ref,ref,b/'slots116/ref/own'),1):
            a=v.sample(pts);a1=a.copy();nz=a1==0
            if nz.any():a1[nz]=fill.sample(pts[nz])
            for jj,lab in enumerate([a,a1]):
                banks[jj].append(np.bincount(lab,weights=w,minlength=size+1)[1:]/w.sum() if len(w) else np.zeros(size))
            t=getattr(r,'tissue','unknown')
            if t not in ('cortex','subcortex','cerebellum','brainstem'):t='unknown'
            if len(w) and np.average(ho.sample(pts)==8,weights=w)>=.5:t='brainstem'
            meta.append((i,getattr(r,'label','unresolved'),t))
        for j,bank in enumerate(banks):
            m=np.stack(bank);vec=m.sum(1);lost=[meta[i] for i in np.flatnonzero(vec==0)]
            np.save(d/sets[k,j]/(cell.replace('/','__')+'.npy'),m.astype('float32'))
            row=dict(rank='',target=k,fill=j,cell=cell,regions=size,mean=vec.mean(),zero=len(lost),empty_slots=int((m.sum(0)==0).sum()),zero_rows='|'.join(f'{i}:{l}' for i,l,t in lost))
            for t in ('cortex','subcortex','cerebellum','brainstem','unknown'):row[t]=sum(vv[2]==t for vv in lost)
            details.append(row);per[j].append(row)
            if j==0 and 'pct' in k:
                raw.append({field:(len(vec) if field=='roi' else row[field]) for field in raw[0]})
    for j,rr in enumerate(per):
        front.append(dict(target=k,rank='',fill=j,zero=sum(r['zero'] for r in rr),cells_with_zero=sum(r['zero']>0 for r in rr),mean=np.mean([r['mean'] for r in rr]),regions=size))
    if 'pct' in k:
        inv.append(dict(base,name=k,regions=size))
        means.append(dict(target=k,mean=front[-2]['mean'],zero=front[-2]['zero']))
write('inventory.csv',inv);write('candidate_cells.csv',raw);write('candidate_means.csv',means)
write('front_cells.csv',details);write('front.csv',front)
ranking=sorted(front,key=lambda r:(int(r['cells_with_zero']),int(r['zero']),-float(r['mean']),int(r['fill']),r['target']))
chosen={};family=set();rows=[]
for row in ranking:
    key=row['target'];group='DiFuMo64' if key.startswith('DiFuMo') else key
    if group in family:continue
    # 5% is a sensitivity analysis only; the 1% map defines the prereadout candidate.
    if key=='DiFuMo64-5pct':continue
    family.add(group);selected=len(chosen)<4
    if selected:chosen[f'A0-{len(chosen)+1}']=sets[key,int(row['fill'])]
    rows.append(dict(row,selected=selected))
write('ranking.csv',rows)
assert len(chosen)==4 and len(raw)==len(inv)*26
p=d/'passed.json';tmp=p.with_suffix('.tmp')
tmp.write_text(json.dumps(dict(selected=chosen,cells=26,candidates=len(inv),combinations=len(read('combinations.csv')),rank_sha256=sha(d/'ranking.csv'))));tmp.replace(p)
