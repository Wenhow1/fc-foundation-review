"""Audit and extract standard AAL116 from the registered ADHD Athena volumes."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

RAW = Path('/data/data_repo/FC_dataset/ADHD-200/fmri/raw')
ATLAS = Path('/disk1/ABIDE/ABIDE1/Resources/aal_roi_atlas.nii.gz')
ATLAS_SHA = '40b1edfa68bccf06f608661b79655726f59485498b665bd9bac7f86394d6b9c2'
RUN = re.compile(r'(?P<id>\d+)_session_(?P<session>\d+)_rest_(?P<run>\d+)')


def identity(path):
    match = RUN.search(path.name)
    if match:
        return tuple(int(match[k]) for k in ('id','session','run'))
    return None


def sources():
    bold={}
    for folder in ('Peking_preproc_filtfix','KKI_preproc_filtfix','OHSU_preproc_filtfix',
                   'NeuroIMAGE','NYU_preproc_filtfix'):
        for path in sorted((RAW/folder).glob('*/sfnwmrda*.nii.gz')):
            key=identity(path)
            if key:
                if key in bold:
                    raise ValueError('Raw source has duplicate session/run keys')
                bold[key]=path
    power={identity(path):path for path in sorted((RAW/'Processed_ADHD_Power').glob('*_power_TS.npy'))
           if identity(path)}
    candidates=defaultdict(list)
    for key,path in bold.items():
        candidates[key[0]].append((power.get(key),path,key[1:]))
    return candidates


def run(args):
    request=json.loads(args.request.read_bytes())
    power=sources()
    counts={}
    for tag,keys in request.items():
        people=[power[int(k.removeprefix('ADHD-200/'))] for k in keys]
        counts[tag]={'n':len(keys),'matched_at_least_one_bold':sum(bool(x) for x in people),
                     'existing_power_with_bold':sum(any(y[0] is not None for y in x) for x in people)}
    print(json.dumps(counts),flush=True)
    if args.out is None:
        return
    import nibabel as nib
    from nibabel.processing import resample_from_to
    import numpy as np
    assert hashlib.sha256(ATLAS.read_bytes()).hexdigest()==ATLAS_SHA
    atlas=nib.load(ATLAS)
    labels=np.unique(np.asanyarray(atlas.dataobj))
    labels=labels[labels>0]
    assert len(labels)==116

    @lru_cache(maxsize=8)
    def labelmap(shape, affine):
        target=(shape,np.asarray(affine).reshape(4,4))
        mapped=np.asanyarray(resample_from_to(atlas,target,order=0).dataobj).reshape(-1)
        return [np.flatnonzero(mapped==label) for label in labels]

    xyz=np.loadtxt(RAW/'PowerVoxMNI.txt')
    assert xyz.shape==(264,3)
    offsets=np.stack(np.meshgrid(*[np.arange(-2,3)]*3,indexing='ij'),axis=-1).reshape(-1,3)
    offsets=offsets[np.sum(offsets**2,axis=1)<=2.5**2]

    def extract(path, power_path):
        image=nib.load(path)
        assert len(image.shape)==4
        region=labelmap(image.shape[:3],tuple(image.affine.ravel()))
        if any(len(v)==0 for v in region):
            return None
        data=image.get_fdata(dtype=np.float32)
        signal=data.reshape(-1,image.shape[3])
        if not np.isfinite(signal).all():
            return None
        series=np.array([signal[ii].mean(0,dtype=np.float64) for ii in region]).T
        if not np.all(series.std(0)>0):
            return None
        if power_path is None:
            centers=np.rint(nib.affines.apply_affine(np.linalg.inv(image.affine),xyz)).astype(int)
            p=np.zeros((len(series),264))
            for j,center in enumerate(centers):
                grid=center+offsets
                grid=grid[((grid>=0)&(grid<image.shape[:3])).all(axis=1)]
                voxel=data[tuple(grid.T)]
                keep=(voxel!=0).any(axis=1)
                if not keep.any():
                    return None
                p[:,j]=voxel[keep].mean(0,dtype=np.float64)
        else:
            p=np.load(power_path,allow_pickle=False)
            if p.shape==(264,len(series)):
                p=p.T
        if p.shape!=(len(series),264) or not np.isfinite(p).all():
            return None
        return series,p

    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    rows={}
    for tag,keys in request.items():
        if args.limit is not None:
            keys=keys[:args.limit]
        for n,key in enumerate(keys,1):
            row=rows.setdefault(key,[])
            for x,bold,run_id in power[int(key.removeprefix('ADHD-200/'))]:
                fname=hashlib.sha256((key+'/'+str(run_id)).encode()).hexdigest()+'.npz'
                target=out/fname
                if not target.is_file():
                    result=extract(bold,x)
                    if result is None:
                        continue
                    ts,p=result
                    temp=out/(fname+'.next.npz')
                    np.savez_compressed(temp,aal=ts,power=p)
                    temp.replace(target)
                row.append(fname)
            if n%50==0 or n==len(keys):
                print(json.dumps(dict(endpoint=tag,processed=n,n=len(keys))),flush=True)
    tmp=out/'manifest.next'
    tmp.write_text(json.dumps(dict(atlas_sha256=ATLAS_SHA,counts=counts,rows=rows))+'\n')
    tmp.replace(out/'manifest.private.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('request',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--limit',type=int)
    run(parser.parse_args())
