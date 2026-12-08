"""Measure the donor parcel masks against the same 16 deep Glasser379 structures."""
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from project_concepts_glasser379 import ROOT, rows, save, sha

OUT = ROOT/'reports/wm_maps_subcortical'


def masks(name, selected, folder):
    if name != 'Power264':
        img = nib.load(folder/('aal.nii.gz' if name=='AAL116' else 'CC200.nii.gz'))
        labels = np.asarray(img.dataobj)
        for row in selected:
            yield labels==int(row['label_key']), img.affine
    else:
        with np.load(folder/'Power264_5mm_MNI2mm.npz') as spheres:
            for row in selected:
                array = np.zeros(tuple(spheres['shape']),dtype=bool)
                array[tuple(spheres[row['support_selector']].T)] = True
                yield array, spheres['affine']


def run(folder, deep):
    ref = nib.load(deep)
    reference = np.asarray(ref.dataobj)
    structures = {int(r['HCP_row']): r['ROI'] for r in rows(ROOT/'reports/glasser379_prep/Glasser379_W.tsv') if r['tissue']=='subcortex'}
    assert len(structures)==16 and sha(deep)=='62361b4a73eacb2af498571b599ed85cc58ab5d68a4cf87b49dd497408923934'
    details, anatomy, totals = [], [], []
    for atlas, n in [('AAL116',12),('CC200',13),('Power264',14)]:
        selected=[r for r in rows(ROOT/f'configs/coordinates/ABIDE_{atlas}.tsv') if r['tissue']=='subcortex']
        assert len(selected)==n
        union=np.zeros(ref.shape, dtype=bool)
        for row,(mask, affine) in zip(selected,masks(atlas,selected,folder)):
            img=nib.Nifti1Image(mask.astype('uint8'),affine)
            mapped=np.asarray(resample_from_to(img,(ref.shape,ref.affine),order=0).dataobj,dtype=bool)
            union |= mapped
            hits={k:int(np.count_nonzero(reference[mapped]==k)) for k in structures}
            best=max(hits,key=hits.get)
            total=sum(hits.values())
            details.append(dict(atlas=atlas, donor_row=row['fc_row'], ROI=row['label'], side=row['hemisphere'],
                                native_vox=int(mask.sum()), native_voxel_mm3=round(abs(np.linalg.det(affine[:3,:3])),4),
                                vox_2mm=int(mapped.sum()), overlap_16_vox=total,
                                top_structure=structures[best] if hits[best] else '',top_structure_vox=hits[best]))
        overlaps=[]
        for k,label in structures.items():
            mask=reference==k
            overlap=int(np.count_nonzero(mask & union))
            frac=overlap/mask.sum()
            overlaps.append((overlap,frac))
            anatomy.append(dict(atlas=atlas, HCP_row=k, structure=label, structure_vox=int(mask.sum()),
                                covered_vox=overlap, fraction=frac))
        total=sum(i for i,_ in overlaps)
        totals.append(dict(atlas=atlas,n_added=n,union_vox_2mm=int(union.sum()),union_mm3=int(union.sum())*8,
                           within_16_mm3=total*8, fraction_of_16=total/np.isin(reference,list(structures)).sum(),
                           fraction_of_union_within_16=total/union.sum(), structures_any=sum(i>0 for i,_ in overlaps),
                           structures_at_least_half=sum(v>=.5 for _,v in overlaps)))
    save(OUT/'coverage_by_donor.tsv', details)
    save(OUT/'coverage_by_structure.tsv', anatomy)
    save(OUT/'coverage_totals.tsv', totals)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('deep',type=Path)
    a=p.parse_args()
    run(a.folder,a.deep)
