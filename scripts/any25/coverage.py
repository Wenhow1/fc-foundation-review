import csv,hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
r=root/'reports'; base=r/'multiview_v1/radius10'
paths=[base/'matrices',base/'fine_scale/matrices',r/'multiscale_views_v2/matrices']
indices=[json.loads((p/'index.json').read_text()) for p in paths]
tissues={}
for row in csv.DictReader((r/'multiscale_views_v2/row_tissues.tsv').open(),delimiter='\t'):
    tissues.setdefault(row['file'],{})[int(row['fc_row'])]=row['tissue']
out=[]
for cell in sorted(indices[0]):
    mats={}
    for p,index,scales in zip(paths,indices,[['CAB12','Yeo7_strict','Yeo17_strict'],['Schaefer100'],['TianS1','TianS2','TianS3','TianS4','Schaefer200']]):
        item=index[cell];f=p/item['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256']
        with np.load(f) as z:mats.update({s:z[s] for s in scales})
    sets={12:['CAB12'],17:['Yeo17_strict'],116:['Schaefer100','TianS1'],254:['Schaefer200','TianS4'],488:list(mats)}
    n=len(mats['CAB12']);cereb=np.array([tissues[item['file']][i]=='cerebellum' for i in range(1,n+1)])
    for k,ss in sets.items():
        m=np.concatenate([mats[s] for s in ss],axis=1);assert m.shape==(n,k)
        has=m.sum(1)>0
        out.append(dict(cell=cell,K=k,ROI=n,zero_rows=int(sum(~has)),empty_columns=int(sum(m.sum(0)==0)),cerebellar_ROI=int(sum(cereb)),assigned_cerebellar_ROI=int(sum(cereb&has))))
with (root/'docs/meetings/2026-11-24/any_atlas_coverage.tsv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(out)
