"""Standalone, versioned FC extraction from completed nonsealed fMRIPrep volumes."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.signal import butter, sosfiltfilt
from workers import BASE, RUN, eligible, sha, template
SEEDS=Path('/data/data_repo/FC_dataset/ADHD-200/fmri/raw/AAL116VoxMNI.txt')
SEED_HASH='c1437ad77dbc4257bc825c55932a50fd045601079876dc125611d8ac6ae3fe0a'

def confound_design(tsv,components):
    metadata=json.loads(tsv.with_suffix('.json').read_text())
    with tsv.open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
    names=sorted(k for k in rows[0] if k.startswith('a_comp_cor_') and metadata.get(k,{}).get('Mask')=='combined' and metadata[k].get('Retained',True))
    if len(names)<components:raise ValueError(f'required {components} combined aCompCor, found {len(names)}')
    cols=[a+s for a in ('trans_x','trans_y','trans_z','rot_x','rot_y','rot_z') for s in ('','_derivative1','_power2','_derivative1_power2')]+names[:components]+['global_signal']
    x=np.array([[float(row[c]) if row[c]!='n/a' else np.nan for c in cols] for row in rows])
    for i,c in enumerate(cols):
        if 'derivative1' in c and np.isnan(x[0,i]):x[0,i]=0
    assert np.isfinite(x).all()
    t=np.linspace(-1,1,len(x))
    return np.column_stack((np.ones(len(t)),t,t*t,x)),cols

def regions(img,brain,sphere_mm):
    tpl,keys,_=template('AAL116')
    labels=np.asarray(resample_from_to(tpl,(img.shape[:3],img.affine),order=0).dataobj)
    yield 'AAL116',[np.where((labels==k)&brain) for k in keys]
    assert sha(SEEDS)==SEED_HASH
    centers=np.loadtxt(SEEDS);assert centers.shape==(116,3)
    lattice=np.argwhere(brain);mm=nib.affines.apply_affine(img.affine,lattice)
    yield 'AAL116sphere',[tuple(lattice[((mm-center)**2).sum(1)<=sphere_mm**2].T) for center in centers]

def process(row,out,components,radius):
    src=RUN/'private'/row['person'];deriv=src/'derivatives'
    [bold]=deriv.rglob('*space-MNI152NLin6Asym*desc-preproc_bold.nii.gz')
    mask=bold.with_name(bold.name.replace('desc-preproc_bold','desc-brain_mask'))
    [conf]=deriv.rglob('*desc-confounds_timeseries.tsv')
    design,cols=confound_design(conf,components);img=nib.load(bold);mi=nib.load(mask)
    tr=float(json.loads(Path(row['json']).read_text())['RepetitionTime'])
    assert .3<tr<5 and img.shape[3]==len(design) and img.shape[:3]==mi.shape and np.allclose(img.affine,mi.affine)
    assert len(design)*tr>=180
    params=dict(code_sha256=sha(Path(__file__)),preprocessed_sha256=sha(bold),confounds_sha256=sha(conf),mask_sha256=sha(mask),
                columns=cols,radius_mm=radius,seed_sha256=SEED_HASH,whole_template=template('AAL116')[2],
                sampling='continuous MNI centres, voxel centres within radius',band_hz=[.01,.1],tr=tr)
    if out.exists():
        rec=json.loads((out/'receipt.json').read_text())
        assert rec['parameters']==params and all(sha(out/k)==v for k,v in rec['files'].items())
        return
    temp=Path(tempfile.mkdtemp(prefix='.pending-',dir=out.parent))
    try:
        vals=img.get_fdata(dtype=np.float32,caching='unchanged')
        for atlas,indices in regions(img,np.asarray(mi.dataobj)>0,radius):
            ts=[]
            for ii in indices:
                x=vals[ii];assert np.isfinite(x).all()
                valid=np.ptp(x,axis=1)>0
                if not valid.any():raise ValueError(atlas+' empty ROI')
                ts.append(x[valid].mean(0,dtype=np.float64))
            y=np.array(ts).T;y-=design@np.linalg.lstsq(design,y,rcond=None)[0]
            y=sosfiltfilt(butter(2,[.01,.1],fs=1/tr,btype='bandpass',output='sos'),y,axis=0).T
            fc=np.corrcoef(y);assert fc.shape==(116,116) and np.isfinite(fc).all()
            np.fill_diagonal(fc,0);np.save(temp/(atlas+'.ts.npy'),y);np.save(temp/(atlas+'.fc.npy'),fc.astype('float32'))
            ij=np.triu_indices(116,1);np.testing.assert_allclose(np.corrcoef(np.load(temp/(atlas+'.ts.npy')))[ij],np.load(temp/(atlas+'.fc.npy'))[ij],atol=1e-6)
        files={p.name:sha(p) for p in temp.glob('*.npy')}
        (temp/'receipt.json').write_text(json.dumps(dict(parameters=params,files=files)))
        temp.rename(out)
    finally:
        if temp.exists():shutil.rmtree(temp)

def main():
    p=argparse.ArgumentParser();p.add_argument('--components',type=int,default=5);p.add_argument('--radius-mm',type=float,default=10)
    p.add_argument('--follow',action='store_true');args=p.parse_args()
    assert args.components>0 and 0<args.radius_mm<=20
    os.umask(0o077)
    dest=BASE/'postprocess_drafts'/f'v1-comp{args.components}-r{args.radius_mm:g}';dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    lock=(dest/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=eligible();assert len(rows)==686
    while True:
        counts=dict(ready=0,complete=0,review=0)
        for row in rows:
            name=row['person'];source=RUN/'private'/name
            if not (source/'workflow.ok').exists():continue
            counts['ready']+=1
            if not (dest/name/'receipt.json').is_file():
                try:process(row,dest/name,args.components,args.radius_mm)
                except ValueError as err:
                    (dest/(name+'.review')).write_text(str(err));counts['review']+=1;continue
            counts['complete']+=1
        tmp=dest/'status.tmp';tmp.write_text(json.dumps(counts));tmp.replace(dest/'status.json')
        if not args.follow:break
        time.sleep(120)
if __name__=='__main__':main()
