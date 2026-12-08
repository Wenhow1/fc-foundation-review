"""Compare voxel centroids with ledger coordinates, retaining the FC row order."""
import argparse
import csv
import gzip
import hashlib
import json
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

ROOT=Path(__file__).resolve().parents[1]
C=ROOT/'configs/coordinates'


def read(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))


def write(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)


def compare(zipfile_path,refdir,cbig,out):
    assert hashlib.sha256(zipfile_path.read_bytes()).hexdigest()=='7b1c68a098f7b5631e8eff76c86c4d96b981e311f3ab67b9623e2bd2752b4c45'
    assert hashlib.sha256((cbig/'cbig400.nii.gz').read_bytes()).hexdigest()=='abb8032840af30603995fd59634fd6bcd816088870de9061bbf90ad42c408d4d'
    assert hashlib.sha256((cbig/'cbig400.txt').read_bytes()).hexdigest()=='f62cdc9de9696e11bda9fe1cd51fc013b1da27ba180d2dcead8f3fd94bf3cbc1'
    centers={}; maps={}
    with zipfile.ZipFile(zipfile_path) as z:
        for name,ref in [('CPAC200',refdir/'CC200.nii.gz'),('Schaefer400',cbig/'cbig400.nii.gz'),
                         ('AAL',refdir/'aal.nii.gz'),('Glasser',None)]:
            member=f'Human/{name}_space-MNI152NLin6_res-1x1x1.nii.gz'
            img=nib.Nifti1Image.from_bytes(gzip.decompress(z.read(member)))
            lab=np.asanyarray(img.dataobj).astype(int)
            ijk=np.column_stack(np.nonzero(lab>0))
            key=lab[tuple(ijk.T)]
            xyz=img.affine[:3,3]+sum(ijk[:,i,None]*img.affine[:3,i] for i in range(3))
            if name=='Glasser':
                key=key+1000*(xyz[:,0]>0)
                keep=xyz[:,0]!=0
                key=key[keep];xyz=xyz[keep]
            nums=np.bincount(key)
            means=np.stack([np.bincount(key,weights=col)/np.maximum(1,nums) for col in xyz.T],axis=1)
            centers[name]={k:means[k] for k in np.flatnonzero(nums)}
            if ref is None:continue
            refimg=resample_from_to(nib.load(ref),(img.shape,img.affine),order=0)
            other=np.asanyarray(refimg.dataobj).astype(np.int32)
            ref_counts=np.bincount(other.ravel())
            stride=int(key.max())+1
            overlap=np.bincount(other[tuple(ijk.T)]*stride+key,minlength=len(ref_counts)*stride).reshape(-1,stride)
            overlap[:,0]=0
            mapped={}
            for k in np.flatnonzero(ref_counts)[1:]:
                scores=2*overlap[k]/(ref_counts[k]+nums)
                j=int(np.argmax(scores))
                mapped[k]=(j,round(scores[j],5))
            maps[name]=mapped
    def lookup(atlas,r):
        i=int(r['fc_row'])
        if atlas in ('CC200','CC200sphere'):
            return 'CPAC200',i,'CC200 label key'
        if atlas in ('AAL116','AAL116sphere','MS-A12_AAL116','OWN-A24_AAL116'):
            i=int(r.get('reference_row') or r.get('reference_best_row') or i)
            return 'AAL',int(aal[i-1]['label_key']),'AAL1 label support (cross-version)'
        if atlas=='Schaefer416' and r['tissue']=='cortex':
            return 'Schaefer400',sch[r['label']],'CBIG 7Network parcel name'
        if atlas.startswith('Glasser') and r.get('label') in glass:
            return 'Glasser',glass[r['label']],'area + MNI x hemisphere (midline excluded)'
        return None
    aal=read(C/'ABIDE_AAL116.tsv')
    glass={r['label']:(int(r['fc_row'])-1)%180+1+1000*(r['hemisphere']=='R') for r in read(C/'ABIDE_Glasser360.tsv')}
    sch={s.split()[1]:int(s.split()[0]) for s in (cbig/'cbig400.txt').read_text().splitlines() if s.strip()}
    detailed=[]; summary=[]
    for item in read(out/'txt_verification.tsv'):
        ds,atlas=item['dataset'],item['atlas']
        rows=read(ROOT/item['coordinate_table'])
        distances=[]
        for r in rows:
            match=lookup(atlas,r)
            if match is None:continue
            name,k,method=match
            if name=='Glasser':j,dice=k,''
            else:j,dice=maps[name][k]
            if j not in centers[name]:continue
            xyz=centers[name][j]
            point=np.array([float(r[t+'_mm']) for t in 'xyz'])
            d=float(np.linalg.norm(xyz-point));distances.append(d)
            detailed.append(dict(dataset=ds,atlas=atlas,fc_row=r['fc_row'],ledger_label=r.get('label') or r.get('mask_file'),
                                 external_atlas=name,anchor=method,anchor_key=k if name!='Glasser' else k%1000,
                                 neuroparc_key=j if name!='Glasser' else j%1000,hemisphere=r.get('hemisphere',''),
                                 best_dice=dice,ledger_x=point[0],ledger_y=point[1],ledger_z=point[2],
                                 neuroparc_x=round(xyz[0],6),neuroparc_y=round(xyz[1],6),neuroparc_z=round(xyz[2],6),
                                 distance_mm=round(d,6)))
        summary.append(dict(dataset=ds,atlas=atlas,rows=len(rows),compared=len(distances),
                            median_mm=round(float(np.median(distances)),5) if distances else 'NA',
                            max_mm=round(max(distances),5) if distances else 'NA'))
    write(out/'neuroparc_distances.tsv',detailed)
    write(out/'neuroparc_coverage.tsv',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('archive','reference_dir','cbig_inputs','report_dir'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    compare(a.archive,a.reference_dir,a.cbig_inputs,a.report_dir)
