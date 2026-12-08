"""School CPU: recover missing registered ADHD/ASD time series, never export BOLD."""
import hashlib,json,os,re,sys,zipfile
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
proj=D.parents[1]
prov=proj/'adhd_provenance_20261118'
os.chdir(prov);sys.path.insert(0,str(prov))
import replay as r
import nibabel as nib
wanted=json.loads((D/'needed.private.json').read_bytes())
sources={};report={};cache=D/'extra';cache.mkdir(exist_ok=True)
def save(key,atlas,x):
    n=264 if atlas=='Power264' else 116
    if x.shape[1]!=n:x=x.T
    if x.ndim!=2 or x.shape[1]!=n or not np.isfinite(x).all():return
    name=hashlib.sha256((key+atlas).encode()).hexdigest()+'.npy'
    np.save(cache/name,x,allow_pickle=False)
    sources.setdefault(key,{})[atlas]=['/root/autodl-tmp/fc/runs/task9/tg0-lw/extra/'+name]
    if x.std(0).min()==0:report['has_constant_roi']=report.get('has_constant_roi',0)+1
people={p['id']:p for p in r.people}
aa=np.load(proj.parent/'experiments/cpac966_augmentation_20261022/timeseries.npz',allow_pickle=False)
idx={int(max(re.findall(r'\d{4,}',k),key=len)):k for k in aa.files if re.findall(r'\d{4,}',k)}
for k in wanted:
    ds,id=k.split('/');num=int(id.removeprefix('sub-'))
    if ds=='ABIDE-I':
        if num in idx:save(k,'AAL116',aa[idx[num]])
    elif ds=='ADHD-200' and num in people:
        p=people[num];run=r.KEY.search(Path(p['fc'][0]).name)[0]
        file=r.keyed(p['bold']).get(run)
        if not file:continue
        img=nib.load(r.check_file(p,file,'bold'));vol=img.get_fdata()
        fn=r.func['Power'];ball=fn['genBall'](2.5)
        ts=np.zeros((264,vol.shape[-1]))
        for i,xyz in enumerate(r.points['Power']):
            vox=fn['getValidCoordsInBall'](vol,fn['convertMNItoIJK'](img.affine,xyz),ball)
            if len(vox):ts[i]=fn['meanTS'](vol,vox)
        save(k,'Power264',ts.T)
        del img,vol
(D/'extra.private.json').write_text(json.dumps(sources));report.update(requested=len(wanted),exported=len(sources))
(D/'complete-series.json').write_text(json.dumps(report))
