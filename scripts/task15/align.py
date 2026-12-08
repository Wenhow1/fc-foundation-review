"""Task 15 rule B. Extract known-order signals and compare the frozen five-person sample."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path

import nibabel as nib
from nibabel.affines import apply_affine
from nibabel.processing import resample_from_to
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter='\t'))


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def freeze(root,index):
    assert sha(index)=='e11b5a6e582bd548896ea5a24d94da3eabda4d586625e45d5e298c6bb688082c'
    roster=json.loads(index.read_text())
    sample={}
    for ds,n in [('SZ_UCLA',171),('MS-A12',60)]:
        required={'AAL116','Power264'} if ds=='SZ_UCLA' else {'AAL116'}
        ids=sorted(r['id'] for r in roster if r['dataset']==ds and required.issubset(r['atlases']))
        assert len(ids)==len(set(ids))==n
        sample[ds]=sorted(np.random.default_rng(11).choice(ids,5,replace=False).tolist())
    path=root/'frozen.json'
    if path.exists():
        assert json.loads(path.read_text())==sample
    else:
        path.write_text(json.dumps(sample))


def exact(raw, atlas, image, data):
    name={'AAL116':'AAL116','Power264':'Power'}[atlas]
    path=raw/f'calculate_TS_ADHD_{name}.py'
    tree=ast.parse(path.read_text())
    required={'meanTS','genBall','isValidVoxel','getValidCoordsInBall','convertMNItoIJK'}
    tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in required]
    env=dict(np=np,npl=np.linalg,itertools=itertools,apply_affine=apply_affine)
    exec(compile(tree,str(path),'exec'),env)
    offsets=env['genBall'](2.5)
    series=[]
    for point in np.loadtxt(raw/f'{name}VoxMNI.txt'):
        center=env['convertMNItoIJK'](image.affine,point)
        vox=env['getValidCoordsInBall'](data,center,offsets)
        series.append(env['meanTS'](data,vox) if len(vox) else np.zeros(image.shape[-1]))
    return np.array(series)


def extract(root,repo,raw,template,ds,only_aal=False):
    people=json.loads((root/'frozen.json').read_text())[ds]
    assert len(people)==len(set(people))==5
    assert sha(template)=='40b1edfa68bccf06f608661b79655726f59485498b665bd9bac7f86394d6b9c2'
    aal=table(repo/'reports/task15_provenance/MS_label_comparison.tsv')
    assert len(aal)==116 and all(int(r['source_row'])==i for i,r in enumerate(aal,1))
    power=table(repo/'configs/coordinates/ABIDE_Power264.tsv')
    assert [int(r['fc_row']) for r in power]==list(range(1,265))
    xyz=[[float(r[k+'_mm']) for k in 'xyz'] for r in power]
    if ds=='SZ_UCLA':
        for line in (repo/'reports/adhd_provenance/source_sha256.txt').read_text().splitlines():
            digest,name=line.split()
            if name.startswith('fmri/raw/') and 'CC200' not in name:assert sha(raw/Path(name).name)==digest
    for person in people:
        path=root/(person+'_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii.gz' if ds=='SZ_UCLA' else person+'_1.nii')
        img=nib.load(path)
        labels=resample_from_to(nib.load(template),(img.shape[:3],img.affine),order=0).get_fdata()
        series={}
        if ds=='SZ_UCLA':
            data=img.get_fdata(dtype=np.float64)
            for atlas in (['AAL116'] if only_aal else ['Power264','AAL116']):
                series['exact_'+atlas]=exact(raw,atlas,img,data)
            if not only_aal:
                grid=np.indices(img.shape[:3]).reshape(3,-1).T
                spheres=cKDTree(apply_affine(img.affine,grid)).query_ball_point(xyz,r=5)
                assert all(len(s) for s in spheres)
                series['Power264']=np.stack([data[tuple(grid[s].T)].mean(0) for s in spheres])
        flat_labels=labels.ravel(order='F')
        keys=np.array([int(row['reference_label_key']) for row in aal])
        assert np.all(np.diff(keys)>0)
        use=np.flatnonzero(np.isin(flat_labels,keys))
        groups=np.searchsorted(keys,flat_labels[use])
        sizes=np.bincount(groups,minlength=len(keys))
        assert sizes.min()>0
        weights=csr_matrix((1/sizes[groups], (groups,use)), shape=(len(keys),flat_labels.size))
        series['AAL116']=np.empty((len(keys),img.shape[-1]))
        for start in range(0,img.shape[-1],12):
            section=slice(start,start+12)
            block=np.asarray(img.dataobj[...,section],dtype=np.float64) if ds=='MS-A12' else data[...,section]
            series['AAL116'][:,section]=weights@block.reshape(flat_labels.size,-1,order='F')
        if ds=='SZ_UCLA':del data
        np.savez(root/(person+'.reference.npz'),**series)
        print(ds,person,img.shape,flush=True)
        del img


def match(a,b):
    assert a.shape==b.shape
    def norm(x):
        v=x-x.mean(1,keepdims=True)
        length=np.linalg.norm(v,axis=1)
        ok=(length>0)&np.isfinite(length)
        return v[ok]/length[ok,None],np.flatnonzero(ok)
    x,ix=norm(a);y,iy=norm(b)
    rr=x@y.T
    i,j=linear_sum_assignment(-rr)
    keys=np.full(len(a),-1); scores=np.full(len(a),np.nan)
    keys[ix[i]]=iy[j];scores[ix[i]]=rr[i,j]
    return keys,scores


def quantiles(x):
    return dict(zip(('min','p05','p25','median','p75','p95','max'),np.quantile(x,[0,.05,.25,.5,.75,.95,1]).tolist()))


def compare(root,ms_ts,sz_root,out):
    people=json.loads((root/'frozen.json').read_text())
    results=[]; records=[]; medians=[]; row_votes=[]
    for ds,atlas,n in [('SZ_UCLA','AAL116',116),('SZ_UCLA','Power264',264),('MS-A12','AAL116',116)]:
        matches=[];scores=[];errors=[]
        for slot,p in enumerate(people[ds],1):
            if ds=='SZ_UCLA':
                folder='processed_ts_aal116' if n==116 else 'processed_ts'
                a=np.load(sz_root/folder/f'Power_{p}_{p}_TS.npy')
            else:
                a=np.loadtxt(ms_ts/(p+'_1.csv'),delimiter=',')
            with np.load(root/(p+'.reference.npz')) as ref:
                if ds=='SZ_UCLA':
                    assert a.shape==ref['exact_'+atlas].shape
                    errors.append(float(np.max(np.abs(a-ref['exact_'+atlas]))))
                keys,r=match(a,ref[atlas])
            assert len(keys)==n
            matches.append(tuple(keys));scores.append(r)
            medians.append(dict(dataset=ds,atlas=atlas,slot=slot,frames=a.shape[1],valid=int(np.isfinite(r).sum()),identity=int((keys==np.arange(n)).sum()),r_median=float(np.nanmedian(r)),exact_max_abs=errors[-1] if errors else ''))
            records.extend(dict(dataset=ds,atlas=atlas,slot=slot,source_row=i+1,reference_row=k+1 if k>=0 else '',r=v if np.isfinite(v) else '') for i,(k,v) in enumerate(zip(keys,r)))
        winner,count=Counter(matches).most_common(1)[0]
        votes=[max((v for k,v in Counter(col).items() if k>=0),default=0) for col in zip(*matches)]
        for i,col in enumerate(zip(*matches)):
            freq=Counter(col)
            corr=np.asarray(scores)[:,i]
            row_votes.append(dict(dataset=ds,atlas=atlas,source_row=i+1,
                                  matched_reference_rows_votes='|'.join(f'{k+1}:{v}' for k,v in sorted(freq.items()) if k>=0),
                                  undefined=freq.get(-1,0),valid_r_median=float(np.nanmedian(corr)) if np.isfinite(corr).any() else ''))
        valid=np.array(scores);subset=[s for k,s in zip(matches,scores) if k==winner]
        ok=count>=4 and min(votes)>=4 and -1 not in winner and np.median(subset)>=.6
        results.append(dict(dataset=ds,atlas=atlas,exact_max_abs=errors,identical_complete_maps=count,
                            rows_agree_4=sum(v>=4 for v in votes),rows=n,
                            standard_pairing=('identity' if winner==tuple(range(n)) else 'permutation') if count>=4 and -1 not in winner else 'inconsistent',
                            standard_pass=bool(ok),matched_r=quantiles(valid[np.isfinite(valid)]),
                            subject_r_medians=sorted(float(np.nanmedian(r)) for r in scores),
                            winning_r_median=float(np.nanmedian(subset)) if count>=4 else None))
    for path,values in [('sample_summary.private.tsv',medians),('row_matches.private.tsv',records),('row_votes.tsv',row_votes)]:
        with (out/path).open('w') as f:
            w=csv.DictWriter(f,values[0],delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(values)
    (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='cmd',required=True)
    f=sub.add_parser('freeze')
    f.add_argument('root',type=Path)
    f.add_argument('index',type=Path)
    e=sub.add_parser('extract')
    for k in ('root','repo','raw','template'):e.add_argument(k,type=Path)
    e.add_argument('ds',choices=['SZ_UCLA','MS-A12'])
    e.add_argument('--only-aal',action='store_true')
    c=sub.add_parser('compare')
    for k in ('root','ms_ts','sz_root','out'):c.add_argument(k,type=Path)
    a=vars(p.parse_args());fn={'freeze':freeze,'compare':compare,'extract':extract}[a.pop('cmd')];fn(**a)
