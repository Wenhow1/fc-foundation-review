"""One-person preprocessing replay. Never enumerate or load a cohort of FC images."""
import csv
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.linalg import eigh
from scipy.sparse import coo_matrix

EDGES=np.triu_indices(360,1)
TOL=1e-5


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def verify_s3(p,headers):
    header=headers.read_text()
    size=int(re.findall(r'Content-Length:\s*(\d+)',header,re.I)[-1])
    etag=re.findall(r'ETag:\s*"([^"]+)"',header,re.I)[-1]
    with p.open('rb') as f:
        parts=[hashlib.md5(b).digest() for b in iter(lambda:f.read(8<<20),b'')]
    actual=hashlib.md5(b''.join(parts)).hexdigest()+'-'+str(len(parts)) if '-' in etag else parts[0].hex()
    assert p.stat().st_size==size and actual==etag
    return {'bytes':size,'etag':etag,'sha256':sha(p)}


def fc(ts):
    assert ts.shape[0]==360 and np.isfinite(ts).all() and (np.ptp(ts,axis=1)>0).all()
    return np.corrcoef(ts)[EDGES]


def corr(x,y):
    return float(np.corrcoef(x,y)[0,1])


def diff(x,y):
    d=np.abs(x-y)
    return {'edge_r':corr(x,y),'mae':float(d.mean()),'max_abs':float(d.max()),
            'edges_beyond_tol':int((d>TOL).sum()),'reproduced':bool((d<=TOL).all())}


def describe(x):
    return {'mean':float(x.mean()),'median':float(np.median(x)),
            'p05_p25_p75_p95':np.quantile(x,[.05,.25,.75,.95]).tolist(),'fraction_positive':float(np.mean(x>0))}


def regress(ts):
    x=ts-ts.mean(1,keepdims=True)
    g=x.mean(0)
    assert g@g>1e-18
    return x-(x@g/(g@g))[:,None]*g


def spectral(ts,w):
    # Participant-specific extraction only. Orient the component by its correlation to the ROI mean.
    mean=np.average(ts,axis=0,weights=w)
    centered=ts-ts.mean(1,keepdims=True)
    cov=centered.T@(centered*w[:,None])
    _,vectors=eigh(cov,subset_by_index=(len(mean)-1,len(mean)-1),check_finite=False)
    pc=vectors[:,-1]
    if pc@(mean-mean.mean())<0:
        pc=-pc
    return mean,pc


def trilinear_matrix(src_shape,xyz):
    lower=np.floor(xyz).astype(int)
    frac=xyz-lower
    rows=[];cols=[];vals=[]
    for delta in itertools.product((0,1),repeat=3):
        idx=lower+delta
        w=np.prod(np.where(delta,frac,1-frac),axis=1)
        good=(idx>=0).all(1)&(idx<src_shape).all(1)&(w>0)
        rows.append(np.flatnonzero(good))
        cols.append(np.ravel_multi_index(idx[good].T,src_shape))
        vals.append(w[good])
    return coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                      shape=(len(xyz),int(np.prod(src_shape)))).tocsr()


def extract(image,bold,atlas,codes,method):
    grid=image.shape[:3]
    flat=bold.reshape(-1,bold.shape[-1])
    if method=='nearest_labels':
        labels=np.asarray(resample_from_to(atlas,(grid,image.affine),order=0).dataobj).ravel()
        groups=[np.flatnonzero(labels==v) for v in codes]
        items=((flat[idx].astype(float),np.ones(len(idx))) for idx in groups)
    elif method=='linear_membership':
        # Interpolate one-hot masks, never ordinal label values.
        points=np.indices(grid).reshape(3,-1).T
        xyz=nib.affines.apply_affine(np.linalg.inv(atlas.affine)@image.affine,points)
        raw=np.asarray(atlas.dataobj).astype(int).ravel()
        use=np.flatnonzero(raw>0)
        onehot=coo_matrix((np.ones(len(use)),(use,raw[use])),shape=(len(raw),raw.max()+1)).tocsr()
        soft=(trilinear_matrix(atlas.shape,xyz)@onehot).tocsc()
        def weighted(code):
            j=slice(soft.indptr[code],soft.indptr[code+1])
            return flat[soft.indices[j]].astype(float),soft.data[j]
        items=(weighted(code) for code in codes)
    elif method=='linear_BOLD_to_atlas':
        labels=np.asarray(atlas.dataobj)
        def sample(code):
            ijk=np.argwhere(labels==code)
            xyz=nib.affines.apply_affine(np.linalg.inv(image.affine)@atlas.affine,ijk)
            x=trilinear_matrix(grid,xyz)@flat
            return x,np.ones(len(x))
        items=(sample(code) for code in codes)
    else:
        raise ValueError(method)
    out=[spectral(x,w) for x,w in items]
    return {k:np.stack([row[i] for row in out]) for i,k in enumerate(('mean','PC1'))}


def main(base,out):
    prev=base/'glasser379_prep_20261116'
    person=json.loads((prev/'cortical_gate/first_person.private.json').read_text())
    key=person['FILE_ID']
    frozen=json.loads((prev/'cortical_gate/abide_cortical_gate.json').read_text())
    assert all(person[k]==v for k,v in frozen.items()) and frozen['checked']==1
    assert Path(key).name==key and int(key.rsplit('_',1)[1])==int(person['SUB_ID'])
    with (prev/'configs/holdouts/abide_ii_210.tsv').open() as f:
        deny={int(r['participant_id']) for r in csv.DictReader(f,delimiter='\t')}
    assert len(deny)==210 and int(person['SUB_ID']) not in deny
    root=Path('/data/data_repo/FC_dataset/ABIDE')
    rowsfile=prev/'configs/glasser_cabnp/cortical_rows.tsv'
    with rowsfile.open() as f:
        rows=sorted(csv.DictReader(f,delimiter='\t'),key=lambda r:int(r['HCP_row_1based']))
    perm=np.array([int(r['ABIDE_row_1based'])-1 for r in rows])
    assert sorted(perm)==list(range(360))
    fs=out/'templates'
    names=(fs/'glasser360NodeNames.txt').read_text().splitlines()
    labelids=np.loadtxt(fs/'glasser360NodeIndex.1D',dtype=int)
    def canon(x):
        return x.replace('Right_','R_').replace('Left_','L_').removesuffix('_ROI').lower()
    alt={canon(n):k for n,k in zip(names,labelids)}
    assert len(alt)==len(set(labelids))==len(names)==360
    registry=base/'atlas_registry_20261110/official/HCP_Tijhuis2022/Glasser/info/MMP_in_MNI_corr.nii.gz'
    atlas_spec={'registry':(registry,[int(r['volume_key']) for r in rows]),
                'brainspaces':(fs/'glasser360MNI.nii.gz',[int(alt[canon(r['ROI'])]) for r in rows])}
    tsfile=root/'fmri/processed_ts_glasser'/(key+'_glasser_TS.npy')
    fcfile=root/'fmri/processed_corr_mat_combined_glasser'/(key+'_glasser.npy')
    oldts=np.load(tsfile)[perm]
    old=np.load(fcfile)[np.ix_(perm,perm)][EDGES]
    replay=diff(fc(oldts),old)
    assert replay['reproduced']
    paths={'global':root/'raw/cpac/filt_global/func_preproc'/(key+'_func_preproc.nii.gz'),'noglobal':out/'noglobal.nii.gz'}
    report={'tolerance':TOL,'frames':oldts.shape[1],'edges':len(old),'old_ts_replay':replay,
            'old_distribution':describe(old),'inputs':{'atlas_sha256':{k:sha(v[0]) for k,v in atlas_spec.items()},
            'row_sha256':sha(rowsfile),'noglobal_s3':verify_s3(paths['noglobal'],out/'noglobal.headers'),
            'global_s3':verify_s3(paths['global'],out/'global.headers'),'old_ts_sha256':sha(tsfile),'old_fc_sha256':sha(fcfile)},
            'extractions':[]}
    ref={}
    for condition,p in paths.items():
        img=nib.load(p)
        if condition=='global':
            grid=img.affine.copy();shape=img.shape
        else:
            assert shape==img.shape and np.array_equal(grid,img.affine)
        data=np.asarray(img.dataobj,dtype=np.float32)
        for atlas_name,(ap,codes) in atlas_spec.items():
            for method in ('nearest_labels','linear_membership','linear_BOLD_to_atlas'):
                for stat,ts in extract(img,data,nib.load(ap),codes,method).items():
                    assert ts.shape==oldts.shape
                    edges=fc(ts)
                    matched=np.asarray([corr(a,b) for a,b in zip(ts,oldts)])
                    report['extractions'].append({'preprocessing':condition,'atlas':atlas_name,'resampling':method,'summary':stat,
                        **diff(edges,old),'roi_ts_median_r':float(np.median(matched)),'roi_ts_min_r':float(matched.min()),
                        'distribution':describe(edges)})
                    if atlas_name=='registry' and method=='nearest_labels' and stat=='mean':
                        ref[condition]=ts
                print(condition,atlas_name,method,flush=True)
    x,y=ref['global'],ref['noglobal']
    assert abs(corr(fc(x),old)-person['minimum_person_edge_r_checked'])<1e-7
    report['global_signal_checks']={}
    for key,a,b in [('old_raw_vs_new_raw',oldts,x),('old_GSR_vs_new_raw',regress(oldts),x),
                    ('old_raw_vs_new_GSR',oldts,regress(x)),('both_GSR',regress(oldts),regress(x)),
                    ('official_noglobal_GSR_vs_new_raw',regress(y),x)]:
        report['global_signal_checks'][key]={**diff(fc(a),fc(b)),'lhs_edge_mean':float(fc(a).mean()),'rhs_edge_mean':float(fc(b).mean())}
    (out/'diagnostic.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
