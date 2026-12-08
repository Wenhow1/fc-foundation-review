"""Validate identity of each Power source row, then transfer only stable cortical network labels."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from audit_abide_raw_pair import cohort, normalized, projectors, read, sha
from encode_abide_people5 import csv_rows


def spatial_votes(img, labels, xyz):
    voxel = nib.affines.apply_affine(np.linalg.inv(img.affine),xyz)
    reach = int(np.ceil(6/np.linalg.svd(img.affine[:3,:3],compute_uv=False).min()))+1
    center = np.rint(voxel).astype(int)
    vox = np.indices((2*reach+1,)*3).reshape(3,-1).T + center - reach
    dist = np.linalg.norm(nib.affines.apply_affine(img.affine,vox)-xyz,axis=1)
    values = np.zeros(len(vox),int)
    valid = ((vox>=0)&(vox<np.array(labels.shape))).all(axis=1)
    values[valid] = labels[tuple(vox[valid].T)]
    center_net = int(values[np.all(vox==center,axis=1)][0])
    votes=[]
    for radius in (4,5,6):
        s=values[dist<=radius]
        counts=np.bincount(s,minlength=13)[1:]
        winner=int(counts.argmax()+1)
        votes.append((winner,float(counts.sum()/len(s)),float(counts.max()/max(1,counts.sum()))))
    return center_net,votes


def audit(out):
    people,roster,prior=cohort(out)
    root=out.parent
    ab=Path('/data/data_repo/FC_dataset/ABIDE')
    excluded={r['id'] for r in people}
    index=root/'abide_person_inventory_20261111/usable_views.private.csv'
    assert sha(index)==read(prior/'freeze.json')['view_index']
    rows=sorted((r for r in csv_rows(index) if r['atlas']=='Power264' and r['SUB_ID'] not in excluded),key=lambda r:int(r['SUB_ID']))
    assert len(rows)==len({r['SUB_ID'] for r in rows})==188
    coords=root/'abide_raw_glasser_power_436_20261112/power_2011.csv'
    mmp=root/'atlas_registry_20261110/official/HCP_Tijhuis2022/Glasser/info/MMP_in_MNI_corr.nii.gz'
    old=read(root/'abide_raw_glasser_power_436_20261112/audit.json')
    assert sha(coords)==old['power_coordinate_sha256'] and sha(mmp)==old['MMP_sha256']
    sums=np.zeros((2,264,264))
    for i,row in enumerate(rows):
        key=Path(row['path']).name.removesuffix('_power.npy')
        bold=nib.load(ab/'raw/cpac/filt_global/func_preproc'/(key+'_func_preproc.nii.gz'))
        ts=np.load(ab/'fmri/processed_ts'/(key+'_power_TS.npy'),mmap_mode='r')
        assert ts.shape==(264,bold.shape[-1])
        _,proj=projectors(tuple(bold.shape[:3]),np.asarray(bold.affine,dtype=np.float64).tobytes(),mmp,coords)
        segment=np.asarray(bold.dataobj[...,:48],dtype=np.float32).reshape(-1,48)
        sums[i%2]+=normalized(ts[:,:48])@normalized(proj@segment).T
    corr=sums/94
    diag=corr.diagonal(axis1=1,axis2=2).copy()
    for mat in corr: np.fill_diagonal(mat,-np.inf)
    margin=diag-corr.max(axis=2)
    checked=(diag.min(0)>=.6)&(margin.min(0)>=.05)
    img=nib.load(mmp)
    table=root/'glasser_matched_epoch10_20261112/configs/glasser_cabnp/cortical_rows.tsv'
    assert sha(table)==read(out/'protocol.json')['mapping_sha256']
    nets=np.zeros(1000,int);names={}
    with table.open() as h:
        for r in csv.DictReader(h,delimiter='\t'):
            n=int(r['network_1based']);nets[int(r['volume_key'])]=n;names[n]=r['network_name']
    labels=nets[np.asarray(img.dataobj).astype(int)]
    info=[]; reasons=Counter()
    for i,coord in enumerate(np.loadtxt(coords,delimiter=',',skiprows=1)):
        idx,*xyz=coord;assert int(idx)==i+1
        center,votes=spatial_votes(img,labels,xyz)
        win=votes[1][0]
        stable=all(a==win and coverage>=.5 and purity>=.7 for a,coverage,purity in votes) and center in (0,win)
        reason='accepted' if stable and checked[i] else ('row_unconfirmed' if not checked[i] else 'spatial_uncertain')
        reasons[reason]+=1
        record=dict(row=i+1,x=int(xyz[0]),y=int(xyz[1]),z=int(xyz[2]),row_r_half1=diag[0,i],row_r_half2=diag[1,i],
                    margin_half1=margin[0,i],margin_half2=margin[1,i],row_confirmed=int(checked[i]),center_network=center,
                    network=win if reason=='accepted' else 0,name=names[win] if reason=='accepted' else 'unassigned',decision=reason)
        for radius,(n,c,p) in zip((4,5,6),votes):
            record.update({f'winner_{radius}mm':n,f'coverage_{radius}mm':c,f'purity_{radius}mm':p})
        info.append(record)
    with (out/'mapping.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=info[0],delimiter='\t');writer.writeheader();writer.writerows(info)
    result={'reference_N':188,'half_sizes':[94,94],'evaluation_subject_overlap':0,'identity_top1_both':int((margin.min(0)>0).sum()),
            'rows_confirmed':int(checked.sum()),'decision_counts':dict(reasons),'by_network':dict(Counter(r['name'] for r in info)),
            'mapping_sha256':sha(out/'mapping.tsv'),'reference_volume_sha256':sha(mmp),'coordinates_sha256':sha(coords),'source_table_sha256':sha(table)}
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('out',type=Path)
    audit(parser.parse_args().out.resolve())
