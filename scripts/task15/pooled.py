"""Fisher-z pooling, one-to-one assignments and leave-one-participant-out checks."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import nibabel as nib
from nibabel.affines import apply_affine

from align import sha, table, quantiles

BASE=Path('/data2/project-user/neurostorm_2d/fc_foundation')
DATA=Path('/data/data_repo/FC_dataset')
INDEX=BASE/'corpus_v2_reader_20261117/cache/index.private.json'


def signed_index():
    assert sha(INDEX)=='e11b5a6e582bd548896ea5a24d94da3eabda4d586625e45d5e298c6bb688082c'
    return json.loads(INDEX.read_text())


def pairs(a,b):
    assert a.shape==b.shape
    def normalized(x):
        x=np.asarray(x,dtype=float)
        x=x-x.mean(axis=1,keepdims=True)
        scale=np.linalg.norm(x,axis=1,keepdims=True)
        return np.divide(x,scale,out=np.full_like(x,np.nan),where=scale>0)
    return normalized(a)@normalized(b).T


def assign(z):
    valid=np.isfinite(z)
    i,j=linear_sum_assignment(-np.where(valid,z,-1.e5))
    result=np.full(len(z),-1)
    ok=valid[i,j]
    result[i[ok]]=j[ok]
    return result


def assess(corr):
    # Only observations of both signals carry weight. Never turn a constant row into a zero correlation.
    z=np.arctanh(np.clip(corr,-1+1e-12,1-1e-12))
    def avg(samples):
        obs=np.isfinite(samples).sum(0)
        return np.divide(np.nansum(samples,axis=0),obs,out=np.full(obs.shape,np.nan),where=obs>0)
    mean=avg(z)
    key=assign(np.tanh(mean))
    loo=np.stack([assign(np.tanh(avg(np.delete(z,i,axis=0)))) for i in range(len(z))])
    stable=(key>=0)&(loo==key).all(0)
    assert len(set(key[stable]))==stable.sum()
    rows=np.arange(len(key))
    r=np.full(len(key),np.nan)
    r[key>=0]=np.tanh(mean[rows[key>=0],key[key>=0]])
    return key,loo,stable,r


def choose(ids,seed):
    ids=sorted(ids)
    return sorted(np.random.default_rng(seed).choice(ids,5,replace=False).tolist())


def calibration(root,repo):
    ids={int(r['id']) for r in signed_index() if r['dataset']=='ADHD-200' and 'Power264' in r['atlases']}
    sealed={int(r['participant_id']) for r in table(repo/'configs/holdouts/adhd_200_216.tsv')}
    assert len(ids)==543 and len(sealed)==216 and not ids&sealed
    manifest=json.loads((BASE/'adhd_provenance_20261118/manifest.private.json').read_text())
    files={}
    for r in manifest:
        if r['id'] not in ids: continue
        assert r['site']!='NYU'
        def runs(paths):
            return {re.search(r'session_\d+_rest_\d+',p)[0]:Path(p) for p in paths}
        ts=runs(r['ts']['Power']);bold=runs(r['bold'])
        common=sorted(bold.keys()&ts.keys())
        if common: files[r['id']]=(bold[common[0]],ts[common[0]])
    selected=choose(files,12)
    coords=np.array([[float(r[k+'_mm']) for k in 'xyz'] for r in table(repo/'configs/coordinates/ABIDE_Power264.tsv')])
    matrices=[];shuffled=[];records=[]
    perm=np.random.default_rng(12015).permutation(len(coords))
    for person in selected:
        bold,ts=files[person]
        assert int(bold.parent.name)==person and int(re.search(r'-(\d+)_session',ts.name)[1])==person
        assert all(p.resolve().is_relative_to(DATA/'ADHD-200/fmri/raw') for p in (bold,ts))
        img=nib.load(bold)
        grid=np.indices(img.shape[:3]).reshape(3,-1).T
        balls=cKDTree(apply_affine(img.affine,grid)).query_ball_point(coords,5.)
        data=img.get_fdata(dtype=np.float32)
        ref=np.stack([data[tuple(grid[g].T)].mean(0,dtype=float) for g in balls])
        orig=np.load(ts)
        matrices.append(pairs(orig,ref));shuffled.append(pairs(orig[perm],ref))
        records.append([person,str(bold),str(ts)])
        del img,data
    (root/'calibration_inputs.private.json').write_text(json.dumps(records))
    result={}
    for name,rs,truth in [('positive',matrices,np.arange(264)),('shuffled',shuffled,perm)]:
        key,loo,stable,r=assess(rs)
        result[name]=dict(correct=int(sum(key==truth)),stable=int(stable.sum()),n=264,
                          correct_stable=int(sum((key==truth)&stable)),paired_r=quantiles(r[np.isfinite(r)]),
                          passed=bool(np.array_equal(key,truth) and stable.mean()>=.95))
    result['eligible_with_paired_run']=len(files)
    result['calibration_input_sha256']=sha(root/'calibration_inputs.private.json')
    (root/'calibration.json').write_text(json.dumps(result,indent=2)+'\n')
    assert result['positive']['passed'] and result['shuffled']['passed']


def draw(root):
    index=signed_index()
    old=json.loads((BASE/'task15_provenance_20261118/rule_b/frozen.json').read_text())
    result={}
    for ds,n in [('SZ_UCLA',171),('MS-A12',60)]:
        ids={r['id'] for r in index if r['dataset']==ds and ('Power264' in r['atlases'] or ds=='MS-A12') and 'AAL116' in r['atlases']}
        assert len(ids)==n and len(set(old[ds])&ids)==5
        result[ds]=choose(ids-set(old[ds]),12)
    (root/'frozen.json').write_text(json.dumps(result))


if __name__=='__main__':
    cmd=sys.argv[1];root=Path(sys.argv[2])
    if cmd=='calibrate':calibration(root,Path(sys.argv[3]))
    elif cmd=='draw':draw(root)
