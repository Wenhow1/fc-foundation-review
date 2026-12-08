import csv,json,os,sys
from pathlib import Path
import numpy as np
b=Path('/root/autodl-tmp/fc/runs/arch25');root=b/'tonight01'
repo=b/'slots45/repo';os.chdir(repo)
sys.path[:0]=[str(repo/'scripts'/x) for x in ('multiscale26','multiview23','')]
from build import OLD,support,fractions
from multiscale_views import Volume,sha,get_ledgers
ref=b/'slots45/d45ref'
sch=root/'schaefer.nii.gz';tian=ref/'Tian_Subcortex_S1_3T_1mm.nii.gz'
assert sha(sch)=='101cb2e643531826e5d52d35751f3cf7134c394b08b8ce0affa259a224350f67'
assert sha(tian)=='cac4fe559304ce97c5e6905c33e7eeff0139750a51dbfdbd1b933c5f6ba10c42'
c,v=Volume.load(sch),Volume.load(tian)
with np.load(ref/'geometry.npz') as z:geom=dict(z)
tables=get_ledgers(geom)
labels=[line.split()[1] for line in (root/'lut.txt').read_text().splitlines() if line.strip()]
hcp=tables['HCP_Schaefer116']
assert list(hcp.loc[hcp.tissue=='cortex','label'])==labels and len(labels)==100
out=root/'schaefer';(out/'matrices').mkdir(exist_ok=True,parents=True)
rows=[]
for cell in sorted(json.loads((OLD/'matrices/index.json').read_text())):
    weights=[];zero=[];cereb=[]
    for i,(r,pts,w,ix) in enumerate(support(cell,geom,tables,ref,ref,b/'slots116/ref/own'),1):
        if len(pts):
            a=c.sample(pts);t=v.sample(pts)
            if ix is not None:
                surface=geom['vertex'][ix]>=0
                a[~surface]=0;t[surface]=0
            ids=np.where(t>0,100+t,a)
            values=fractions(ids,w,116)
        else:values=np.zeros(116)
        if not values.any():
            lab=f"{i} {getattr(r,'label','')}"
            zero.append(lab)
            if getattr(r,'tissue',None)=='cerebellum':cereb.append(lab)
        weights.append(values)
    mat=np.stack(weights);assert np.all(mat.sum(1)<=1.000001)
    np.save(out/'matrices'/(cell.replace('/','__')+'.npy'),mat)
    rows.append(dict(cell=cell,n=len(mat),mean_assignment=mat.sum(1).mean(),empty=int((mat.sum(0)==0).sum()),zero_rows='|'.join(zero),zero_cerebellar='|'.join(cereb)))
assert len(rows)==26
with (out/'coverage.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
