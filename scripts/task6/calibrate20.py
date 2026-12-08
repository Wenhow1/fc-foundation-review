"""Isolated ABIDE-I calibration using the school's ABIDE-II image, flags and output spaces."""
import csv
import fcntl
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy.signal import butter, sosfiltfilt

os.umask(0o077)
root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'abide2_fmriprep_admission/code'))
import workers as prep

def prepare_dataset(row, folder):
    ds=folder/'bids';ds.mkdir(exist_ok=True)
    prep.dump(ds/'dataset_description.json',dict(Name="ABIDE-I calibration",BIDSVersion="1.6.0",DatasetType="raw"))
    subject=row['person']
    mounts=[]
    for kind,label,source in [('anat','T1w','t1'),('func','task-rest_bold','bold')]:
        where=ds/subject/kind;where.mkdir(parents=True,exist_ok=True)
        p=where/(subject+'_'+label+'.nii.gz');p.touch(exist_ok=True)
        mounts.extend(['--ro-bind',row[source],'/inputs/'+str(p.relative_to(ds))])
        if kind=='func':
            prep.dump(where/(subject+'_'+label+'.json'),{'RepetitionTime':row['tr'],'TaskName':'rest'})
    return ds,mounts

def compare(folder,tr,truth):
    dr=folder/'derivatives'
    [bp]=list(dr.rglob('*space-MNI152NLin6Asym*desc-preproc_bold.nii.gz'))
    [cp]=list(dr.rglob('*desc-confounds_timeseries.tsv'))
    image=nib.load(bp);mask=nib.load(str(bp).replace('desc-preproc_bold','desc-brain_mask'))
    assert mask.shape==image.shape[:3] and np.allclose(mask.affine,image.affine)
    atlas=root.parent/'task14_cerebellar_control_20261118/templates/aal.nii.gz'
    assert prep.sha(atlas)=='40b1edfa68bccf06f608661b79655726f59485498b665bd9bac7f86394d6b9c2'
    template=np.asarray(resample_from_to(nib.load(atlas),(mask.shape,mask.affine),order=0).dataobj)
    good=np.asarray(mask.dataobj)>0
    with (root.parent/'sealed1125/code/ABIDE_AAL116.tsv').open() as f: keys=[int(r['label_key']) for r in csv.DictReader(f,delimiter='\t')]
    with cp.open() as f:conf=list(csv.DictReader(f,delimiter='\t'))
    meta=prep.read(cp.with_suffix('.json'))
    motion=[p+s for p in ('trans_x','trans_y','trans_z','rot_x','rot_y','rot_z') for s in ('','_derivative1','_power2','_derivative1_power2')]
    comp=sorted(k for k in conf[0] if k.startswith('a_comp_cor_') and meta.get(k,{}).get('Mask','').lower()=='combined' and meta[k].get('Retained',True))
    assert len(comp)>=5
    cols=motion+comp[:5]
    X=np.array([[0. if i==0 and 'derivative1' in k and r[k]=='n/a' else float(r[k]) for k in cols] for i,r in enumerate(conf)])
    assert np.isfinite(X).all() and len(X)==image.shape[-1]
    t=np.linspace(-1,1,len(X));X=np.column_stack((np.ones_like(t),t,t*t,X))
    raw=image.get_fdata(dtype=np.float32,caching='unchanged')
    means=[]
    for k in keys:
        vox=raw[(template==k)&good]
        assert len(vox)>0 and np.isfinite(vox).all()
        means.append(vox.mean(axis=0,dtype=np.float64))
    y=np.stack(means,axis=1)
    cleaned=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    filtered=sosfiltfilt(butter(2,[.01,.1],fs=1/tr,btype='bandpass',output='sos'),cleaned,axis=0)
    v=np.corrcoef(filtered.T)[np.triu_indices(116,1)];expected=truth[np.triu_indices(116,1)]
    diff=v-expected
    assert np.isfinite(diff).all()
    return dict(frames=len(t),edges=len(diff),r=float(np.corrcoef(v,expected)[0,1]),mae=float(abs(diff).mean()),
                signed_q05_q50_q95=np.quantile(diff,[.05,.5,.95]).tolist(),max_abs=float(abs(diff).max()))

def run():
    private=root/'calibration20'
    lock=(private/'prep.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    roster=prep.read(root/'recipe20/roster.json')
    clean=set(prep.read(root/'Clean.json')['people'])
    assert len(set(roster))==20 and all('ABIDE-I/'+p in clean for p in roster)
    idx=root.parent/'coordinate_v2_task17/revision-6ibr87eg'
    cache={r['id']:r for r in prep.read(idx/'index.private.json') if r['dataset']=='ABIDE-I'}
    license_path=prep.installed_license()
    if license_path is None:raise RuntimeError("Existing school fMRIPrep runtime is not ready")
    for i,p in enumerate(roster):
        folder=private/str(i)
        if not all((folder/(k+'.ok')).is_file() for k in ('t1','bold')) or (folder/'comparison.json').exists(): continue
        paths={k:folder/(k+'.nii.gz') for k in ('t1','bold')}
        assert all(prep.sha(v)==(folder/(k+'.ok')).read_text().strip() for k,v in paths.items())
        t1,bold=[nib.load(paths[k]) for k in ('t1','bold')]
        assert len(t1.shape)==3 and len(bold.shape)==4
        unit=bold.header.get_xyzt_units()[1];tr=float(bold.header.get_zooms()[3])*{'sec':1,'msec':.001,'usec':.000001}[unit]
        assert .3<tr<5.
        row=dict(person='sub-'+str(int(p)).zfill(7),tr=tr,**{k:str(v) for k,v in paths.items()})
        if not (folder/'preprocessed.ok').exists():
            with patch.object(prep,'dataset',prepare_dataset):prep.prepare(row,folder,license_path)
            (folder/'preprocessed.ok').touch()
        r=cache[p];target=idx/r['cache'];assert prep.sha(target)==r['sha256']
        with np.load(target) as z: stats=compare(folder,tr,z['fc_AAL116'])
        prep.dump(folder/'comparison.json',dict(slot=i+1,**stats))
if __name__=='__main__':run()
