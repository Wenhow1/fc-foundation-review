"""Generate matched ALE weights independently of behavioral data."""
import argparse
import csv
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from nimare.dataset import Dataset
from nimare.utils import get_template
from nimare.meta.cbma.ale import ALE
from working_memory_column import ROOT, SOURCES, read_groups, sha

WORK = ROOT.parent/'fc-working-memory'
BASE = ROOT/'reports/working_memory'
OUT = WORK/'hcp_wm_null'


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def setup():
    global mask_xyz, sizes, atlas, labels, keys
    mask=get_template('ale_2mm',mask='brain')
    mask_xyz=nib.affines.apply_affine(mask.affine,np.argwhere(mask.get_fdata()>0))
    raw=WORK/'inputs/working_memory_subject_groups_MNI.txt'
    ledger=BASE/'v328/group_ledger.tsv'
    counts=json.loads((BASE/'v328/ale_counts.json').read_text())
    assert sha(raw)==counts['raw_sha256'] and sha(ledger)==counts['ledger_sha256']
    groups=read_groups(raw)
    pooled=defaultdict(set)
    ns={}
    for r in rows(ledger):
        if r['decision']=='include':
            k=r['group']
            xyz=groups[int(r['block'])-1][2]
            if r['keep_lines_1based']:
                xyz=[xyz[int(i)-1] for i in r['keep_lines_1based'].split(',')]
            pooled[k].update(xyz)
            assert ns.setdefault(k,int(r['n_ale']))==int(r['n_ale'])
    sizes=[(k,ns[k],len(points)) for k,points in pooled.items()]
    assert len(sizes)==328 and sum(s[2] for s in sizes)==8024
    path=WORK/'inputs/MMP_in_MNI_corr.nii.gz'
    assert sha(path)==SOURCES['atlas']
    atlas=nib.load(path)
    labels=np.asarray(atlas.dataobj,dtype=int).ravel()
    table=ROOT/'configs/glasser_cabnp/cortical_rows.tsv'
    assert sha(table)==SOURCES['row_table']
    keys=[int(r['volume_key']) for r in sorted(rows(table),key=lambda r:int(r['ABIDE_row_1based']))]
    expected=np.array([float(r['W']) for r in rows(BASE/'v328/sleuth_W.tsv')])
    np.testing.assert_allclose(project(nib.load(BASE/'v328/working_memory_ALE_z.nii.gz')),expected,rtol=1e-12,atol=1e-14)


def project(img):
    pos=nib.Nifti1Image(np.maximum(img.get_fdata(),0),img.affine)
    z=resample_from_to(pos,(atlas.shape,atlas.affine),order=1).get_fdata().ravel()
    values=np.bincount(labels,weights=z)[keys]/np.bincount(labels)[keys]
    assert np.isfinite(values).all() and values.min()>=0 and values.sum()>0
    return values/values.sum()


def generate(i):
    rng=np.random.default_rng(2026111400+i)
    studies={}
    for k,n,size in sizes:
        x,y,z=mask_xyz[rng.choice(len(mask_xyz),size,replace=False)].T
        studies[k]={'contrasts':{'group':{'coords':dict(space='MNI',x=x.tolist(),y=y.tolist(),z=z.tolist()),'metadata':{'sample_sizes':[n]}}}}
    data=Dataset(studies,target='ale_2mm')
    assert len(data.coordinates)==8024
    result=ALE(null_method='approximate').fit(data)
    w=project(result.get_map('z',return_type='image'))
    tmp=OUT/f'{i:03d}.tmp.npy'
    np.save(tmp,w)
    tmp.replace(OUT/f'{i:03d}.npy')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    setup()
    receipt=OUT/'timing.json'
    if not receipt.exists():
        start=time.perf_counter()
        generate(1)
        secs=time.perf_counter()-start
        receipt.write_text(json.dumps(dict(seconds=secs,estimated_199_seconds=199*secs,
            count=99 if secs*199>10800 else 199,mask_voxels=len(mask_xyz),seed1=2026111401),indent=2)+'\n')
    timing=json.loads(receipt.read_text())
    print(timing,flush=True)
    missing=[i for i in range(1,timing['count']+1) if not (OUT/f'{i:03d}.npy').exists()]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup) as pool:
        for _ in pool.map(generate,missing):
            pass
