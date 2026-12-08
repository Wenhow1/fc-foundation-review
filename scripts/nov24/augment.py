"""School-side spatial matrices for additional ABIDE views; no participant input."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
import nibabel as nib
d=Path(sys.argv[1]);base=Path('/data2/project-user/neurostorm_2d/fc_foundation')
def find(name):
 q=next((p for p in (d/'spatial'/name,base/'coordinates_templates_20261117'/name) if p.is_file()),None)
 if q is None:raise FileNotFoundError(name)
 return q
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def vol(p):
 im=nib.load(p);return im,np.asarray(im.dataobj)
def apply(aff,xyz):return xyz@aff[:3,:3].T+aff[:3,3]
def sample(v,xyz):
 im,data=v;ijk=np.rint(apply(np.linalg.inv(im.affine),xyz)).astype(int);ok=np.all((ijk>=0)&(ijk<data.shape),axis=1);ids=np.zeros(len(xyz),int);ids[ok]=data[tuple(ijk[ok].T)];return ids
def build(atlas):
 root=d/'spatial';info=json.loads((root/'sources.json').read_text());sch=json.loads((root/'source.json').read_text())['files']
 banks={}
 for scale,n in [('Schaefer100',100),('Schaefer200',200),('TianS1',16),('TianS2',32),('TianS3',50),('TianS4',54)]:
  name=(f'Schaefer2018_{n}Parcels_17Networks_order_FSLMNI152_1mm.nii.gz' if scale.startswith('Sch') else f'Tian_Subcortex_S{scale[-1]}_3T_1mm.nii.gz')
  p=find(name);assert sha(p)==(sch if scale=='Schaefer100' else info)[name]['sha256']
  banks[scale]=vol(p),n
 rows=list(csv.DictReader((root/f'ABIDE_{atlas}.tsv').open(),delimiter='\t'))
 if atlas=='Power264':
  with np.load(find('Power264_5mm_MNI2mm.npz')) as z:points=[apply(z['affine'],z[f'roi_{i:03}']) for i in range(1,265)]
 else:
  im,lab=vol(Path(rows[0]['support_path']));points=[apply(im.affine,np.argwhere(lab==int(r['label_key']))) for r in rows]
 mats={}
 for s,(v,n) in banks.items():
  mats[s]=np.stack([np.bincount(sample(v,pts),minlength=n+1)[1:]/len(pts) if len(pts) else np.zeros(n) for pts in points]).astype('f')
 for s,n in [('Yeo7_strict',7),('Yeo17_strict',17),('CAB12',12)]:
  tab=list(csv.DictReader((root/('ABIDE_'+atlas)/f'{s}.tsv').open(),delimiter='\t'))
  assert [r['label'] for r in tab]==[r['label'] for r in rows]
  cols=[k for k in tab[0] if k.startswith('K')];assert len(cols)==n
  mats[s]=np.array([[r[k] for k in cols] for r in tab],dtype='f')
 mats['valid']=np.array([i not in (4,9) if atlas=='Power264' else True for i in range(len(rows))])
 assert all(np.isfinite(v).all() for v in mats.values())
 np.savez_compressed(d/f'{atlas}.npz',**mats)
for a in ['Power264','Glasser360']:build(a)
