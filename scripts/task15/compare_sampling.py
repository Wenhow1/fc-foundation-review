"""Run the prespecified same-row extraction comparison in the task's server directory."""
import csv
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from nibabel.processing import resample_from_to
from scipy.spatial import cKDTree

from align import exact, sha, table

BASE=Path('/data2/project-user/neurostorm_2d/fc_foundation')
DATA=Path('/data/data_repo/FC_dataset')
RAW=DATA/'ADHD-200/fmri/raw'
OLD=BASE/'task14_provenance_20261118/content'
POOLED=BASE/'task15_provenance_20261118/pooled_b'


def scans():
    index=BASE/'corpus_v2_reader_20261117/cache/index.private.json'
    assert sha(index)=='e11b5a6e582bd548896ea5a24d94da3eabda4d586625e45d5e298c6bb688082c'
    roster={(r['dataset'],r['id']) for r in json.loads(index.read_text())}
    seen=set()
    for folder in (POOLED,POOLED/'extension'):
        people=json.loads((folder/'frozen.json').read_text())['SZ_UCLA']
        assert len(set(people))==5 and not seen.intersection(people)
        for p in people:
            assert ('SZ_UCLA',p) in roster
            seen.add(p)
            bold=folder/'inputs'/(p+'_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii.gz')
            yield 'SZ_UCLA',len(seen),bold,{a:DATA/'SZ_UCLA'/d/f'Power_{p}_{p}_TS.npy' for a,d in
                                            [('AAL116','processed_ts_aal116'),('Power264','processed_ts')]}
    m=BASE/'task14_provenance_20261118/results/pairs.private.tsv'
    assert sha(m)=='14eeb74276c4b7a24aed08bed2684bda46b832c0d9437e5c8cb19d59e2c98608'
    paths={r['person']:Path(r['ts']) for r in table(m) if r['dataset']=='COBRE' and r['atlas']=='AAL116'}
    old=json.loads((OLD/'selected.private.json').read_text())
    slot={s['slot']:s['person'] for s in old}
    extra=np.random.default_rng(1422).choice(sorted(set(paths)-set(slot.values())),5,replace=False)
    slot.update(enumerate(extra,6))
    matched=json.loads((BASE/'task14_bd/matched.private.json').read_text())
    assert [i for i,k in matched]==[2,4,5,7,8] and len(set(k for i,k in matched))==5
    for i,k in matched:
        p=slot[i];assert ('COBRE',p) in roster and p in paths[p].name
        name=f'fmri_{k}.nii.gz'
        bold=BASE/'task14_bd'/name
        if not bold.exists():bold=OLD/name
        yield 'COBRE',i,bold,{'AAL116':paths[p]}


def row_r(x,y):
    x=x-x.mean(axis=1,keepdims=True)
    y=y-y.mean(axis=1,keepdims=True)
    with np.errstate(invalid='ignore',divide='ignore'):
        return (x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))


def run():
    for line in Path('reports/adhd_provenance/source_sha256.txt').read_text().splitlines():
        digest,path=line.split()
        if path.startswith('fmri/raw/') and 'CC200' not in path:assert sha(RAW/Path(path).name)==digest
    aal=BASE/'coordinates_templates_20261117/aal.nii.gz'
    assert sha(aal)=='40b1edfa68bccf06f608661b79655726f59485498b665bd9bac7f86394d6b9c2'
    keys=[int(r['label_key']) for r in table(Path('configs/coordinates/ABIDE_AAL116.tsv'))]
    xyz=np.array([[float(r[k+'_mm']) for k in 'xyz'] for r in table(Path('configs/coordinates/ABIDE_Power264.tsv'))])
    records=[]
    for ds,slot,bold,paths in scans():
        img=nib.load(bold);data=img.get_fdata(dtype=float)
        for a,path in paths.items():
            y=np.load(path).astype(float)
            if a=='AAL116':
                labels=np.asanyarray(resample_from_to(nib.load(aal),(img.shape[:3],img.affine),order=0).dataobj)
                ref=np.stack([data[labels==key].mean(0) for key in keys])
            else:
                grid=np.indices(img.shape[:3]).reshape(3,-1).T
                groups=cKDTree(apply_affine(img.affine,grid)).query_ball_point(xyz,5.)
                ref=np.stack([data[tuple(grid[g].T)].mean(0) for g in groups])
            sphere=exact(RAW,a,img,data)
            assert y.shape==sphere.shape==ref.shape
            ra,rb=row_r(y,ref),row_r(y,sphere)
            ok=np.isfinite(ra)&np.isfinite(rb)
            assert ok.any()
            ma,mb=np.median(ra[ok]),np.median(rb[ok])
            # Independent Pearson implementation on one common ROI per person/method.
            i=np.flatnonzero(ok)[0]
            np.testing.assert_allclose([ra[i],rb[i]],[np.corrcoef(y[i],r[i])[0,1] for r in (ref,sphere)],atol=1e-12)
            records.append(dict(dataset=ds,atlas=a,slot=slot,frames=y.shape[1],valid=int(ok.sum()),a=float(ma),b=float(mb),d=float(ma-mb)))
        del img,data
    Path('people.private.json').write_text(json.dumps(records,indent=2))
    summary=[]
    for (ds,a),n in Counter((r['dataset'],r['atlas']) for r in records).items():
        assert n==(10 if ds=='SZ_UCLA' else 5)
        group=[r for r in records if (r['dataset'],r['atlas'])==(ds,a)]
        delta=np.array([r['d'] for r in group]);med=np.median(delta)
        verdict='a' if min(delta)>0 and med>=.05 else 'b' if max(delta)<0 and med<=-.05 else 'indistinguishable'
        summary.append(dict(dataset=ds,atlas=a,n=n,median_a=np.median([r['a'] for r in group]),median_b=np.median([r['b'] for r in group]),
                            wins_a=int(sum(delta>0)),wins_b=int(sum(delta<0)),ties=int(sum(delta==0)),median_d=med,
                            range_d=[min(delta),max(delta)],valid_range=[min(r['valid'] for r in group),max(r['valid'] for r in group)],verdict=verdict))
    Path('summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
