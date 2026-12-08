"""Apply the prespecified physical-radius comparison to the archived matched scans."""
import argparse
import ast
import itertools
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine

from compare_sampling import BASE, RAW, row_r, scans
from align import sha, table

RADII = (5., 7.5, 10.)


def functions(raw, atlas, hashes):
    name = 'Power' if atlas == 'Power264' else 'AAL116'
    script = raw/f'calculate_TS_ADHD_{name}.py'
    coords = raw/f'{name}VoxMNI.txt'
    assert all(sha(p)==hashes[p.name] for p in (script, coords))
    tree = ast.parse(script.read_text())
    needed = {'convertMNItoIJK', 'genBall', 'getValidCoordsInBall', 'meanTS', 'isValidVoxel'}
    tree.body = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in needed]
    env = dict(np=np, npl=np.linalg, apply_affine=apply_affine, itertools=itertools)
    exec(compile(tree,str(script),'exec'), env)
    return env, np.loadtxt(coords)


def extract(bold, raw, hashes, radii=RADII):
    img = nib.load(bold)
    data = img.get_fdata(dtype=float)
    axes = img.affine[:3,:3]
    result = {'voxel_mm':np.linalg.norm(axes,axis=0), 'image_sha256':sha(bold)}
    for atlas in ('AAL116','Power264'):
        env, points = functions(raw,atlas,hashes)
        for i,radius in enumerate(radii):
            bound = int(np.ceil(radius/np.linalg.svd(axes,compute_uv=False).min()))
            grid = np.array(list(itertools.product(range(-bound,bound+1), repeat=3)))
            offsets = grid[np.linalg.norm(grid@axes.T,axis=1)<=radius+1e-8]
            if np.allclose(axes.T@axes,np.eye(3)*result['voxel_mm'][0]**2,atol=1e-8,rtol=0):
                original = env['genBall'](radius/result['voxel_mm'][0])
                assert np.array_equal(offsets,original)
            y = np.full((len(points),img.shape[3]),np.nan)
            for j,point in enumerate(points):
                center=env['convertMNItoIJK'](img.affine,point)
                v=env['getValidCoordsInBall'](data,center,offsets)
                if len(v):
                    y[j]=env['meanTS'](data,v)
            result[f'{atlas}_{i}']=y
    return result


def main(root, repo, local, radii=RADII):
    hashes={line.split()[1].split('/')[-1]:line.split()[0] for line in
            (repo/'reports/adhd_provenance/source_sha256.txt').read_text().splitlines()}
    root.mkdir(exist_ok=True,parents=True)
    if local:
        seen=set()
        for folder in (local,local/'extension'):
            ids=json.loads((folder/'frozen.json').read_text())['SZ_UCLA']
            assert len(set(ids))==5 and not seen.intersection(ids)
            for p in ids:
                f=folder/(p+'_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii.gz')
                np.savez(root/(p+'.npz'),**extract(f,Path('/tmp/adhd13/fmri/raw'),hashes,radii))
            seen.update(ids)
        return
    manifest=BASE/'task14_provenance_20261118/results/pairs.private.tsv'
    assert sha(manifest)=='14eeb74276c4b7a24aed08bed2684bda46b832c0d9437e5c8cb19d59e2c98608'
    cobre={r['person']:r for r in table(manifest) if r['dataset']=='COBRE' and r['atlas']=='Power264'}
    observations=[]
    for ds,slot,bold,paths in scans():
        person=paths['AAL116'].name.split('_')[1]
        if ds=='COBRE':
            record=cobre[person];power=Path(record['ts'])
            assert sha(power)==record['ts_sha256']
            paths={**paths,'Power264':power}
        cache=root/(person+'.npz')
        if cache.exists():
            with np.load(cache) as z:
                assert str(z['image_sha256'])==sha(bold)
                refs=dict(z)
                if not all(f'{a}_{i}' in refs for a in paths for i in range(len(radii))):
                    refs=extract(bold,RAW,hashes,radii)
        else:
            refs=extract(bold,RAW,hashes,radii)
        for atlas,path in paths.items():
            old=np.load(path)
            ys=[refs[f'{atlas}_{i}'] for i in range(len(radii))]
            assert all(y.shape==old.shape for y in ys)
            rs=np.array([row_r(old,y) for y in ys])
            common=np.isfinite(rs).all(0)
            assert common.any()
            med=np.median(rs[:,common],axis=1)
            observations.append(dict(dataset=ds,atlas=atlas,slot=slot,rows=int(common.sum()),
                                     voxel_mm=refs['voxel_mm'].tolist(),scores=med.tolist(),
                                     image_sha256=str(refs['image_sha256']),ts_sha256=sha(path)))
    (root/'people.private.json').write_text(json.dumps(observations,indent=2,allow_nan=False)+'\n')
    out=[]
    for ds in ('SZ_UCLA','COBRE'):
        for atlas in ('AAL116','Power264'):
            group=[r for r in observations if (r['dataset'],r['atlas'])==(ds,atlas)]
            assert len(group)==len({r['slot'] for r in group})==(10 if ds=='SZ_UCLA' else 5)
            scores=np.array([r['scores'] for r in group])
            margins=np.array([scores[:,i]-np.max(np.delete(scores,i,axis=1),axis=1) for i in range(len(radii))]).T
            wins=(margins>0).sum(0)
            winner=np.flatnonzero(np.min(margins,axis=0)>=.02)
            assert len(winner)<=1
            out.append(dict(dataset=ds,atlas=atlas,n=len(group),radii_mm=radii,medians=np.median(scores,0).tolist(),
                            unique_wins=wins.tolist(),min_leads=margins.min(0).tolist(),median_leads=np.median(margins,0).tolist(),
                            max_leads=margins.max(0).tolist(),verdict_mm=radii[winner[0]] if len(winner) else None,
                            row_counts=sorted({r['rows'] for r in group}),grids=sorted({tuple(r['voxel_mm']) for r in group})))
    (root/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('repo',type=Path)
    p.add_argument('--local-sz',type=Path)
    p.add_argument('--extended',action='store_true',help='Also compare 12.5 and 15 mm')
    a=p.parse_args()
    main(a.root,a.repo,a.local_sz,RADII+(12.5,15.) if a.extended else RADII)
