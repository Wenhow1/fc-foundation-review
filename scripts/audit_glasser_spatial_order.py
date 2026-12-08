"""Compare cached FC time-series rows with references re-extracted from paired ABIDE BOLD, without diagnosis."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

w=Path.cwd()
root=w.parent
ab=Path('/data/data_repo/FC_dataset/ABIDE')
base=root/'atlas_registry_20261110/official/HCP_Tijhuis2022/Glasser/info/MMP_in_MNI_corr.nii.gz'
region_map=nib.load(base)
codes=np.r_[1:181,201:381]
inputdir=root/'abide_fusion_people5_20261111'
roster=json.loads((inputdir/'folds.private.json').read_text())
people={r['id'] for r in roster if len(r['views'])==5}
eligible=defaultdict(list)
with (root/'abide_person_inventory_20261111/people.private.csv').open(encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        if row['SUB_ID'] in people:
            eligible[row['site']].append(row['FILE_ID'])
def normalized(x):
    x=x-x.mean(1,keepdims=True)
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)
def stats(C):
    ind=np.arange(360);best=C.argmax(1)
    chosen=linear_sum_assignment(-C)[1]
    return {'identity_best':int(np.sum(best==ind)), 'hemi_swap_best':int(np.sum(best==(ind+180)%360)),
        'rowbest_median':float(np.median(C.max(1))), 'identity_median':float(np.median(C[ind,ind])),
        'swap_median':float(np.median(C[ind,(ind+180)%360])), 'assigned_median':float(np.median(C[ind,chosen])),
        'assigned_min':float(np.min(C[ind,chosen])), 'assigned_r_gt_0999':int((C[ind,chosen]>.999).sum())}
groups=[[],[]]
output=[]
for site,keys in sorted(eligible.items()):
    for group,key in enumerate(sorted(keys)[:2]):
        p=ab/'raw/cpac/filt_global/func_preproc'/(key+'_func_preproc.nii.gz')
        ts=np.load(ab/'fmri/processed_ts_glasser'/(key+'_glasser_TS.npy'))
        im=nib.load(p)
        if im.shape[-1]!=ts.shape[1]:continue
        labels=np.asarray(resample_from_to(region_map,(im.shape[:3],im.affine),order=0).dataobj).ravel().astype(int)
        take=np.flatnonzero(np.isin(labels,codes));ix=np.searchsorted(codes,labels[take])
        wt=1/np.bincount(ix,minlength=360)[ix]
        proj=csr_matrix((wt,(ix,take)),shape=(360,len(labels)))
        series=im.get_fdata(dtype=np.float32,caching='unchanged').reshape(-1,im.shape[-1])
        C=normalized(ts)@normalized(proj@series).T
        groups[group].append(C)
        output.append({'site':site,'replicate':group,**stats(C)})
    print(site,flush=True)
A,B=[np.mean(x,axis=0) for x in groups]
assign=linear_sum_assignment(-A)[1]
other=linear_sum_assignment(-B)[1]
out={'template':base.name,'participants':len(output),'sites':len(eligible),'samples':output,
     'group_sizes':list(map(len,groups)), 'group_summary':[stats(A),stats(B)],
     'independent_mapping_agree':int((assign==other).sum()),'same_heldout_top':int((assign==B.argmax(1)).sum()),
     'heldout_lowest_assigned':float(np.min(B[np.arange(360),assign]))}
(w/'spatial_summary.json').write_text(json.dumps(out,indent=2))
np.savez(w/'correlation_evidence.npz',group1=A,group2=B,codes=codes)
