"""Screen a fixed leading BOLD segment per subject for cohort-wide spatial order consistency."""
import csv,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix


def normalized(a):
    a=a-a.mean(axis=1,keepdims=True)
    rms=np.linalg.norm(a,axis=1,keepdims=True)
    return np.divide(a,rms,out=np.zeros_like(a),where=rms>0)


def audit_group(args):
    people,full=args
    root=Path.cwd().parent
    ab=Path('/data/data_repo/FC_dataset/ABIDE')
    atlas=nib.load(root/'atlas_registry_20261110/official/HCP_Tijhuis2022/Glasser/info/MMP_in_MNI_corr.nii.gz')
    codes=np.r_[1:181,201:381]
    projectors={}
    sums=np.zeros((5,360,360))
    short_sums=np.zeros_like(sums) if full else None
    counts=np.zeros(5,dtype=int)
    medians=[]; swaps=[]; frames=[]
    for i,row in enumerate(people):
        k=row['fold']
        key=row['FILE_ID']
        bold=nib.load(ab/'raw/cpac/filt_global/func_preproc'/(key+'_func_preproc.nii.gz'))
        ts=np.load(ab/'fmri/processed_ts_glasser'/(key+'_glasser_TS.npy'),mmap_mode='r')
        assert ts.shape==(360,bold.shape[-1])
        grid=(bold.shape[:3],bold.affine.tobytes())
        if grid not in projectors:
            labels=np.asarray(resample_from_to(atlas,(bold.shape[:3],bold.affine),order=0).dataobj).ravel().astype(int)
            pos=np.flatnonzero(np.isin(labels,codes)); idx=np.searchsorted(codes,labels[pos])
            weights=1/np.bincount(idx,minlength=360)[idx]
            projectors[grid]=csr_matrix((weights,(idx,pos)),shape=(360,len(labels)))
        nt=ts.shape[1] if full else min(64,ts.shape[1])
        volume=np.asarray(bold.dataobj[...,:nt],dtype=np.float32)
        region_ts=projectors[grid]@volume.reshape(-1,nt)
        corr=normalized(ts[:,:nt]) @ normalized(region_ts).T
        if full:
            short_sums[k]+=normalized(ts[:,:64]) @ normalized(region_ts[:,:64]).T
        sums[k]+=corr; counts[k]+=1
        medians.append(float(np.median(np.diag(corr))))
        swaps.append(float(np.median(corr[np.arange(360),(np.arange(360)+180)%360])))
        frames.append(nt)
        if (i+1)%50==0:print("chunk", len(people), i+1, flush=True)
    return sums,short_sums,counts,medians,swaps,frames,set(projectors)


def main(full=False, workers=1):
    root=Path.cwd().parent
    persons=json.loads((root/'abide_fusion_people5_20261111/folds.private.json').read_text())
    folds={r['id']:r['fold'] for r in persons if len(r['views'])==5}
    with (root/'abide_person_inventory_20261111/people.private.csv').open(encoding='utf-8-sig') as f:
        people=[row for row in csv.DictReader(f) if row['SUB_ID'] in folds]
    assert len(people)==436
    for row in people:
        row['fold']=folds[row['SUB_ID']]
    jobs=[(people[j::workers],full) for j in range(workers)]
    if workers==1:
        parts=[audit_group(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts=list(pool.map(audit_group,jobs))
    sums=sum(p[0] for p in parts)
    short_sums=sum(p[1] for p in parts) if full else None
    counts=sum(p[2] for p in parts)
    medians=[m for p in parts for m in p[3]]
    swaps=[m for p in parts for m in p[4]]
    frames=[m for p in parts for m in p[5]]
    projectors=set.union(*(p[6] for p in parts))
    def stats(m):
        j=linear_sum_assignment(-m)[1]
        return {'matching_rows':int((j==np.arange(360)).sum()),'nonidentity_pairs_1based':[[int(i+1),int(j[i]+1)] for i in np.flatnonzero(j!=np.arange(360))],'diagonal_top':int((m.argmax(1)==np.arange(360)).sum()),
                'min_diagonal_r':float(m.diagonal().min()),'median_diagonal_r':float(np.median(m.diagonal()))}
    result={'count':len(people),'reference_grid_count':len(projectors),'frame_range':[min(frames),max(frames)],
            'all':stats(sums.sum(0)/counts.sum()),'folds':[stats(m/c) for m,c in zip(sums,counts)],
            'participants_identity_median_exceeds_swap':int((np.array(medians)>swaps).sum()),
            'person_diagonal_median_r_range':[min(medians),max(medians)]}
    if full:
        result['short_all']=stats(short_sums.sum(0)/counts.sum())
        result['short_folds']=[stats(m/c) for m,c in zip(short_sums,counts)]
    path='cohort_full_spatial.json' if full else 'cohort_spatial.json'
    Path(path).write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--full", action="store_true")
    p.add_argument("--workers",type=int,choices=range(1,7),default=1)
    args=p.parse_args();main(args.full,args.workers)
