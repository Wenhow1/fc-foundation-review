"""Data-only ABIDE-I QC. Write identifiable coverage rows exclusively on the server."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

ATLAS_SHA = '62361b4a73eacb2af498571b599ed85cc58ab5d68a4cf87b49dd497408923934'
FIELDS = ['participant_id','file_id','hcp_row','label','reference_voxels_on_bold_grid',
          'in_fov_voxels','finite_voxels','all_zero_voxels','constant_voxels','effective_voxels',
          'effective_fraction','all_zero','constant','insufficient','reason']


@lru_cache(maxsize=8)
def masks(atlas_path, shape, affine_bytes):
    atlas = nib.load(atlas_path)
    affine = np.frombuffer(affine_bytes, dtype=np.float64).reshape(4,4)
    corners = list(itertools.product(*[(-1,n) for n in atlas.shape]))
    vox = nib.affines.apply_affine(np.linalg.inv(affine) @ atlas.affine, corners)
    lo = np.floor(vox.min(0)).astype(int)
    hi = np.ceil(vox.max(0)).astype(int)
    extended = affine.copy()
    extended[:3,3] = nib.affines.apply_affine(affine, lo)
    full = np.asarray(resample_from_to(atlas,(tuple(hi-lo+1),extended),order=0).dataobj)
    fov = np.asarray(resample_from_to(atlas,(shape,affine),order=0).dataobj)
    return [(np.where(fov==n), int(np.count_nonzero(full==n))) for n in range(361,380)]


def inspect(item):
    pid,file_id,path,atlas,labels=item
    img=nib.load(path)
    if len(img.shape)!=4 or img.shape[-1]<2:
        raise ValueError('Expected 4D BOLD')
    targets=masks(atlas,img.shape[:3],img.affine.tobytes())
    bold=np.asarray(img.dataobj)
    rows=[]
    for j,(idx,expected) in enumerate(targets):
        if expected==0 or len(idx[0])>expected:
            raise ValueError('Inconsistent grid counts')
        ts=bold[idx]
        finite=np.isfinite(ts).all(axis=1)
        clean=ts[finite]
        zero=np.all(clean==0,axis=1)
        const=clean.max(axis=1)==clean.min(axis=1) if len(clean) else np.empty(0,bool)
        variable=clean[~const]
        fraction=len(variable)/expected
        mean=variable.mean(0,dtype=np.float64) if len(variable) else None
        roi_zero=bool(np.all(clean==0)) if len(clean) else None
        roi_const=bool(np.ptp(mean)==0) if mean is not None else (True if len(clean) else None)
        reasons=[]
        if fraction<.5:
            reasons.append('effective_below_half')
        if not len(variable) or roi_const:
            reasons.append('no_variable_roi_signal')
        rows.append(dict(zip(FIELDS,[pid,file_id,361+j,labels[j],expected,len(ts),int(finite.sum()),int(zero.sum()),
                           int(const.sum()),len(variable),fraction,roi_zero,roi_const,bool(reasons),'+'.join(reasons)])))
    return rows


def inspect_available(item):
    try:
        return inspect(item)
    except (EOFError, OSError, nib.filebasedimages.ImageFileError) as exc:
        pid,file_id,_,_,labels=item
        reason='unreadable_BOLD_'+type(exc).__name__
        return [dict(participant_id=pid,file_id=file_id,hcp_row=361+j,label=label,reason=reason)
                for j,label in enumerate(labels)]


def run(args):
    assert hashlib.sha256(args.atlas.read_bytes()).hexdigest()==ATLAS_SHA
    with args.rows.open() as handle:
        mapping={int(r['fc_row_1based']):r['fc_label'] for r in csv.DictReader(handle,delimiter='\t')}
    labels=[mapping[k] for k in range(361,380)]
    with args.deny.open() as handle:
        denied={int(r['participant_id']) for r in csv.DictReader(handle,delimiter='\t')}
    assert len(denied)==210
    base=Path('/data/data_repo/FC_dataset/ABIDE')
    with (base/'meta/Phenotypic_V1_0b_preprocessed1.csv').open(encoding='utf-8-sig') as handle:
        people={r['FILE_ID']:int(r['SUB_ID']) for r in csv.DictReader(handle)}
    jobs=[]
    for p in sorted((base/'raw/cpac/filt_global/func_preproc').glob('*_func_preproc.nii.gz')):
        file_id=p.name.removesuffix('_func_preproc.nii.gz')
        pid=people[file_id]
        assert pid not in denied and p.resolve().is_relative_to(base)
        jobs.append((pid,file_id,p,args.atlas,labels))
    assert len(set(j[0] for j in jobs))==len(jobs)==884
    args.out.mkdir(exist_ok=True)
    paths=[args.out/x for x in ('coverage.private.tsv','insufficient.private.tsv')]
    full_path=args.out/'coverage.private.tsv'
    pending=full_path.with_suffix('.tmp')
    # Preserve completed people after an interrupted read; resume only a matching ordered prefix.
    prior=[]
    if pending.exists():
        with pending.open() as handle:
            prior=list(csv.DictReader(handle,delimiter='\t'))
        assert len(prior)%19==0
        for i,row in enumerate(prior):
            assert len(row)==len(FIELDS) and None not in row.values()
            assert (int(row['participant_id']),row['file_id'],int(row['hcp_row']))==(jobs[i//19][0],jobs[i//19][1],361+i%19)
    done=len(prior)//19
    with pending.open('a' if done else 'w') as f,ProcessPoolExecutor(args.workers) as pool:
        writer=csv.DictWriter(f,FIELDS,delimiter='\t')
        if not done:
            writer.writeheader()
        for n,rows in enumerate(pool.map(inspect_available,jobs[done:]),done+1):
            writer.writerows(rows)
            f.flush()
            if n%50==0:
                print(n,flush=True)
    pending.replace(full_path)
    summarize(args.out)


def summarize(out):
    full=out/'coverage.private.tsv'
    with full.open() as handle:
        rows=list(csv.DictReader(handle,delimiter='\t'))
    assert len(rows)==len({(r['participant_id'],r['hcp_row']) for r in rows})==884*19
    flags=[r for r in rows if r['insufficient']=='True']
    missing=[r for r in rows if r['reason'].startswith('unreadable_BOLD_')]
    assert all(r['insufficient'] in ('True','False') or r in missing for r in rows)
    affected={r['participant_id'] for r in flags}
    unavailable={r['participant_id'] for r in missing}
    assert not affected & unavailable and len(missing)==19*len(unavailable)
    paths=[full]
    for name,selected in [('insufficient.private.tsv',flags),('unassessable.private.tsv',missing)]:
        dest=out/name
        with dest.open('w') as handle:
            w=csv.DictWriter(handle,FIELDS,delimiter='\t')
            w.writeheader()
            w.writerows(selected)
        paths.append(dest)
    index=out/'insufficient_people.private.tsv'
    by_person={}
    for r in flags:
        by_person.setdefault(r['participant_id'],[]).append(r['label'])
    with index.open('w') as handle:
        w=csv.writer(handle,delimiter='\t')
        w.writerow(['participant_id','n_flagged_structures','structures'])
        for pid,labels in by_person.items():
            w.writerow([pid,len(labels),','.join(labels)])
    paths.append(index)
    stats={}
    for label in dict.fromkeys(r['label'] for r in rows):
        group=[r for r in rows if r['label']==label and r['insufficient']]
        assert len(group)==884-len(unavailable)
        fractions=[float(r['effective_fraction']) for r in group]
        counts=[int(r['effective_voxels']) for r in group]
        stats[label]={'flagged':sum(r['insufficient']=='True' for r in group),'effective_fraction_min':min(fractions),
                      'effective_fraction_median':float(np.median(fractions)),'effective_voxels_min':min(counts),
                      'effective_voxels_max':max(counts),'all_zero_people':sum(r['all_zero']=='True' for r in group),
                      'constant_people':sum(r['constant']=='True' for r in group),'no_finite_voxels_people':sum(int(r['finite_voxels'])==0 for r in group)}
    summary={'people':884,'assessable_people':884-len(unavailable),'unassessable_people':len(unavailable),
             'unassessable_reason_counts':dict(Counter(r['reason'] for r in missing if r['hcp_row']=='361')),
             'subject_structure_rows':len(rows),'people_flagged':len(affected),
             'definition':'Effective voxels finite at all frames and varying. Insufficient if <50% of complete registered structure grid, no variable voxel, or constant mean across variable voxels. Unreadable BOLD is recorded separately.',
             'atlas_sha256':ATLAS_SHA,'private_file_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
             'by_structure':stats}
    (out/'coverage_summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for field in ('atlas','rows','deny','out'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    run(parser.parse_args())
