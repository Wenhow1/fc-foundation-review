import json,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from nibabel import load
from nibabel.processing import resample_from_to
Q=Path(__file__).resolve().parents[1]
D=Q/'task25'
sys.path.insert(0,str(Q))
from external16.protocol import write,digest
atlas=Q.parent/'arch25/slots45/d45ref'
cc=load(atlas/'CC200.nii.gz');aa=load(atlas/'aal.nii.gz')
a=np.asarray(resample_from_to(aa,cc,order=0).dataobj).astype(int); c=np.asarray(cc.dataobj).astype(int)
vol=abs(np.linalg.det(cc.affine[:3,:3]))
groups={'basal_ganglia_thalamus':[7001,7002,7011,7012,7021,7022,7101,7102],
        'hippocampus_amygdala':[4101,4102,4201,4202],
        'cerebellum_vermis':[int(x) for x in np.unique(a) if x>=9000]}
output={}
for name,ids in groups.items():
    assert set(ids)<=set(np.unique(a))
    counts=Counter(map(int,c[np.isin(a,ids)&(c>0)]))
    output[name]=dict(n_roi=len(counts),mm3=sum(counts.values())*vol,per_roi_mm3={str(k):v*vol for k,v in counts.items()})
write(D/'cc200.json',dict(groups=output,voxel_mm3=vol,cc_sha=digest(atlas/'CC200.nii.gz'),aal_sha=digest(atlas/'aal.nii.gz')))
idx=json.loads((Q.parent/'task10/index.private.json').read_text())
clean=json.loads((Q.parent/'task6/split-design/Clean.json').read_text())['people']
assert set(idx)<=set(clean)
rows=defaultdict(list)
for person,views in idx.items():
    for atlas,files in views.items():
        for file in files:
            ar=np.load(Q.parent/'task10/series'/file,mmap_mode='r')
            rows[person.split('/')[0],atlas].append((person,int(ar.shape[0])))
write(D/'series.json',dict(verified_people=len(idx),total=len(clean),libraries=Counter(k.split('/')[0] for k in clean),
    view_counts={ds+'/'+at:dict(n=len(set(k for k,t in v)),T_min=min(t for k,t in v),T_max=max(t for k,t in v)) for (ds,at),v in rows.items()}))
