"""Reintegrate disjoint cortical, subcortical and cerebellar labels on each registered ROI support."""
import argparse
import csv
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

scripts=Path('/root/autodl-tmp/fc/runs/arch25/slots45/repo/scripts')
sys.path[:0]=[str(scripts/'multiscale26'),str(scripts/'multiview23'),str(scripts)]
from build import OLD, support, fractions
from multiscale_views import CAB, Volume, sha, get_ledgers


def audit(ref, volumes, own, targets, out, sch, count, checksum):
    checks=dict((name,h) for h,name in (line.split(maxsplit=1) for line in Path('reports/multiscale_views/reference_sha256.txt').read_text().splitlines()))
    def reference(name):
        path=ref/name
        assert sha(path)==checks[name],name
        return path
    for name in ('aal.nii.gz','CC200.nii.gz','MMP_in_MNI_corr.nii.gz','Power264_5mm_MNI2mm.npz'):
        if (ref/name).exists() and name in checks:reference(name)
    for name,h in {'shen268.nii.gz':'675f9174c0c418e30f95e7e9fd84be4fdf3b705656fbb22164aeca8546f0c21d',
                   'Shen_1mm_368_parcellation.nii.gz':'3a71fbed474c67cad8210be44e9e53568c576522a218dcbfca5cfb46c0b22c2f',
                   'iPA_391.nii.gz':'0bc91ba1a9f733303a9010b57b070ec771b9a04a73f73f67f642e04e018464ed'}.items():
        if (volumes/name).exists():assert sha(volumes/name)==h
    with np.load(reference('geometry.npz'),allow_pickle=False) as z:
        geom={k:z[k] for k in z if k.startswith('row_') or k in {'vertex','structure','volume_affine','voxel_ijk','xyz_mni_mm','support_measure'}}
    tables=get_ledgers(geom)
    path=targets/'Tian_Subcortex_S1_3T_1mm.nii.gz'
    assert sha(path)==json.loads(Path('reports/multiscale_views_v2/sources.json').read_text())[path.name]['sha256']
    tian=Volume.load(path)
    assert sha(sch)==checksum
    yeo=Volume.load(sch)
    np.testing.assert_array_equal(np.unique(yeo.data),np.arange(count+1))
    cab=nib.load(reference(CAB));axis=cab.header.get_axis(1)
    np.testing.assert_array_equal(axis.name,geom['structure'])
    np.testing.assert_array_equal(axis.voxel,geom['voxel_ijk'])
    surface=axis.surface_mask;ijk=tuple(axis.voxel[~surface].T)
    names=axis.name.astype(str)
    cereb=np.char.startswith(names,'CIFTI_STRUCTURE_CEREBELLUM_')
    brainstem=names=='CIFTI_STRUCTURE_BRAIN_STEM'
    # Tissue code is independent of coverage of the CAB network map.
    tissue=np.zeros(axis.volume_shape,np.int16)
    tissue[ijk]=np.where(cereb[~surface],2,np.where(brainstem[~surface],3,1))
    tissue=Volume(tissue,axis.affine)
    cabvol=np.zeros(axis.volume_shape,np.int16)
    cabvol[ijk]=np.asarray(cab.dataobj)[0,~surface].astype(int)*cereb[~surface]
    cabvol=Volume(cabvol,axis.affine)
    inv=json.loads((OLD/'matrices/index.json').read_text());assert len(inv)==26
    out.mkdir(exist_ok=True,parents=True)
    (out/'cab_native.json').write_text(json.dumps(dict(nonempty_labels=[int(x) for x in np.unique(cabvol.data) if x>0])))
    records=[]; index={}; missing={}
    for cell,item in sorted(inv.items()):
        weights=[];labels=[];is_cereb=[]
        try:
            samples=list(support(cell,geom,tables,ref,volumes,own))
        except FileNotFoundError as err:
            missing[cell]=str(err); continue
        for i,(row,pts,w,ix) in enumerate(samples,1):
            labels.append(f"{i}:{getattr(row,'label','unresolved')}")
            is_cereb.append(getattr(row,'tissue','')=='cerebellum')
            if len(pts)==0:
                weights.append(np.zeros(count+28));continue
            dom=tissue.sample(pts)
            if ix is not None:dom=np.where(surface[ix],0,np.where(cereb[ix],2,np.where(brainstem[ix],3,1)))
            sub=tian.sample(pts);sub[(dom==2)|(dom==3)]=0
            if ix is not None:sub[surface[ix]]=0
            cortex=yeo.sample(pts);cortex[(dom!=0)|(sub>0)]=0
            cere=cabvol.sample(pts);cere[dom!=2]=0
            if ix is not None:cere=np.where(cereb[ix],np.asarray(cab.dataobj)[0,ix],0).astype(int)
            assert np.all((cortex>0).astype(int)+(sub>0)+(cere>0)<=1)
            weights.append(np.concatenate([fractions(ids,w,k) for ids,k in [(cortex,count),(sub,16),(cere,12)]]))
        mat=np.stack(weights)
        file=cell.replace('/','__')+'.npy'
        np.save(out/file,mat,allow_pickle=False)
        index[cell]=dict(file=file,sha256=sha(out/file))
        empty=np.sum(mat,axis=0)==0
        over=np.flatnonzero(mat.sum(1)>1+1e-10)
        records.append(dict(cell=cell,ROI=len(mat),zero_count=int((mat.sum(1)==0).sum()),zero_rows=';'.join(labels[i] for i in np.flatnonzero(mat.sum(1)==0)),empty_cortex=sum(empty[:count]),empty_tian=sum(empty[count:count+16]),empty_cab=sum(empty[count+16:]),cab_nonempty=12-sum(empty[count+16:]),cerebellar_ROI=sum(is_cereb),cerebellar_assigned=sum(np.array(is_cereb)&(mat[:,count+16:].sum(1)>0)),over_one=';'.join(labels[i] for i in over)))
        assert not len(over)
    with (out/'coverage.tsv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]),delimiter='\t');writer.writeheader();writer.writerows(records)
    (out/'missing.json').write_text(json.dumps(missing,indent=2))
    (out/'partial-index.json').write_text(json.dumps(index,indent=2))
    if len(index)==26 and not missing:
        (out/'index.json').write_text(json.dumps(index,indent=2))
if __name__=='__main__':
    import os
    b=Path('/root/autodl-tmp/fc/runs/arch25');d=b/'task5'
    os.chdir(b/'slots45/repo')
    ref=b/'slots45/d45ref'
    for count,sch in [(100,b/'tonight01/schaefer.nii.gz'),(200,d/'Schaefer200.nii.gz')]:
        target=d/str(count+28)
        checksum='101cb2e643531826e5d52d35751f3cf7134c394b08b8ce0affa259a224350f67' if count==100 else (d/'s200.sha').read_text().strip()
        audit(ref,ref,b/'slots116/ref/own',ref,target,sch,count,checksum)
        assert len(json.loads((target/'index.json').read_text()))==26
        for cell in json.loads((target/'index.json').read_text()):
            name=cell.replace('/','__')+'.npy'
            np.testing.assert_allclose(np.load(target/name)[:,-12:],np.load(b/'slots116/full45'/name)[:,-12:],rtol=0,atol=1e-12)
