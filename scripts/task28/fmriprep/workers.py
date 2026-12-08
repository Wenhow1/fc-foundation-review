"""School CPU fMRIPrep, one matched T1/rest input per namespace, isolated derivatives."""
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
from scipy.signal import butter, sosfiltfilt

FC=Path('/data2/project-user/neurostorm_2d/fc_foundation')
OLD=FC/'task28_expansion'
BASE=FC/'abide2_fmriprep_admission'
RUN=BASE/'v21_0_1'
BIDS=Path('/data/data_repo/FC_dataset/ABIDE2')
sys.path.insert(0,str(OLD/'code'))
from extract import template
from nibabel.processing import resample_from_to

def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def dump(p,x):
    tmp=p.with_suffix('.incoming')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def check_image(image):
    description=read(BASE/'runtime/config2.json')
    assert description['architecture']=='amd64'
    return dict(s.split('=',1) for s in description['config']['Env'] if '=' in s)
def eligible():
    f=BASE/'candidates.private.json'
    assert sha(f)=='f6c9c0ceaa051d2bbc15e437d321dfd41917830f1dbd7a856a15ae52ebd20595'
    deny=OLD/'code/abide_ii_210.tsv'
    assert sha(deny)=='c03abd2492d9bf687a4c2aed33d237a91fa16a2875534b9bf97b0df4e0f5103f'
    forbidden={int(r['participant_id'].removeprefix('sub-')) for r in csv.DictReader(deny.open(),delimiter='\t')}
    rows={r['person']:r for r in read(OLD/'private/inventory.json') if r['dataset']=='ABIDE-II'}
    people=[]
    for item in read(f):
        person=item['person'];r=rows[person]
        assert re.fullmatch(r'sub-\d+',person) and int(person[4:]) not in forbidden
        roots=[BIDS/t/('ABIDEII-'+r['site'])/person for t in ('RawData','bides')]
        assert item['T1']==r['t1'] and item['BOLD']==r['bold']
        assert any(all(root in Path(r[k]).resolve(strict=True).parents for k in ('bold','t1')) for root in roots)
        people.append(r)
    assert len(people)==len(rows)==686
    return sorted(people,key=lambda r:(r['site']!='EMC_1',r['person']))

def dataset(r,folder):
    site,person=r['site'],r['person']
    ds=folder/'bids';ds.mkdir(exist_ok=True)
    dump(ds/'dataset_description.json',dict(Name='ABIDE-II same-visit structural and rest',BIDSVersion='1.6.0',DatasetType='raw'))
    mounts=[];side=Path(r['json']).resolve(strict=True)
    for name,datatype,source in [('T1w','anat',Path(r['t1'])),('task-rest_bold','func',Path(r['bold']))]:
        parent=ds/person/datatype;parent.mkdir(parents=True,exist_ok=True)
        path=parent/(person+'_'+name+'.nii.gz');path.touch(exist_ok=True)
        mounts.extend(['--ro-bind',str(source),'/inputs/'+str(path.relative_to(ds))])
        if datatype=='func':
            assert side.is_relative_to(BIDS) and (side.parent in source.parents or side.parent.parent in source.parents)
            md=read(side);tr=float(md['RepetitionTime']);assert .3<tr<5
            if 'AcquisitionDuration' in md:
                header = nib.load(source).header
                unit = header.get_xyzt_units()[1]
                scale = {'sec': 1., 'msec': .001, 'usec': .000001}.get(unit)
                if ('VolumeTiming' in md or scale is None or
                        not np.isclose(header.get_zooms()[3] * scale, tr, atol=1e-4)):
                    raise ValueError('Ambiguous acquisition timing; review source metadata')
                # BIDS 1.6 functional timing uses TR or AcquisitionDuration.
                del md['AcquisitionDuration']
            md['TaskName']='rest';dump(parent/(person+'_'+name+'.json'),md)
        else:
            js=source.with_name(source.name[:-7]+'.json')
            if js.is_file():dump(parent/(person+'_'+name+'.json'),read(js))
    return ds,mounts

def prepare(r,folder,license_path):
    image=BASE/'runtime/fmriprep-bundle/rootfs';env=check_image(image)
    ds,mounts=dataset(r,folder)
    out=folder/'derivatives';work=folder/'work'
    out.mkdir(exist_ok=True);work.mkdir(exist_ok=True)
    args=['bwrap','--die-with-parent','--unshare-all','--ro-bind',str(image),'/','--dev','/dev','--proc','/proc','--ro-bind','/sys','/sys','--tmpfs','/tmp','--clearenv']
    env.update(HOME='/tmp',TEMPLATEFLOW_HOME='/home/fmriprep/.cache/templateflow',FS_LICENSE='/license/license.txt',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='4')
    for k,v in env.items():args.extend(['--setenv',k,v])
    args+=['--ro-bind',str(ds),'/inputs',*mounts,'--tmpfs','/license','--ro-bind',str(license_path),'/license/license.txt',
           '--bind',str(out),'/outputs','--bind',str(work),'/work','--chdir','/work',
           'fmriprep','/inputs','/outputs','participant','--participant-label',r['person'][4:],
           '--fs-license-file','/license/license.txt','--fs-no-reconall','--notrack','--ignore','slicetiming','fieldmaps',
           '--nthreads','6','--omp-nthreads','4','--mem_mb',str(min(10000, int(os.environ.get('FMR_BUDGET_GIB','13')) * 1024 - 2048)),'--output-spaces','MNI152NLin2009cAsym:res-2','MNI152NLin6Asym:res-2','-w','/work']
    with (folder/'participant.log').open('ab') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)

def extract(r,folder):
    files=folder/'derivatives'
    [bold]=list(files.rglob('*space-MNI152NLin6Asym*desc-preproc_bold.nii.gz'))
    mask=bold.with_name(bold.name.replace('desc-preproc_bold','desc-brain_mask'))
    [conf]=list(files.rglob('*desc-confounds_timeseries.tsv'));meta=read(conf.with_suffix('.json'))
    with conf.open() as f: records=list(csv.DictReader(f,delimiter='\t'))
    cols=[v+s for v in ('trans_x','trans_y','trans_z','rot_x','rot_y','rot_z') for s in ('','_derivative1','_power2','_derivative1_power2')]
    comps=sorted(k for k in records[0] if k.startswith('a_comp_cor_') and str(meta.get(k,{}).get('Mask','')).lower()=='combined' and meta[k].get('Retained',True))
    assert len(comps)>=5
    cols+=comps[:5]+['global_signal']
    X=np.array([[float(row[k]) if row[k]!='n/a' else np.nan for k in cols] for row in records])
    for j,k in enumerate(cols):
        if 'derivative1' in k and np.isnan(X[0,j]):X[0,j]=0.
    assert np.isfinite(X).all()
    n=len(X);t=np.linspace(-1,1,n);X=np.column_stack((np.ones(n),t,t*t,X))
    img=nib.load(str(bold));maskimg=nib.load(str(mask))
    assert n==img.shape[-1]==nib.load(r['bold']).shape[-1] and img.shape[:3]==maskimg.shape and np.allclose(img.affine,maskimg.affine)
    tr=float(read(Path(r['json']))['RepetitionTime']);assert n*tr>=180 and tr*.2<1
    valid=np.asarray(maskimg.dataobj)>0;data=img.get_fdata(dtype=np.float32,caching='unchanged')
    sos=butter(2,[.01,.1],fs=1/tr,btype='bandpass',output='sos')
    passed={}
    for atlas in ('AAL116','CC200'):
        ref,keys,ev=template(atlas)
        labels=np.asarray(resample_from_to(ref,(img.shape[:3],img.affine),order=0).dataobj)
        ts=[];coverage=[]
        for k in keys:
            voxel=data[(labels==k)&valid]
            assert np.isfinite(voxel).all()
            ok=np.ptp(voxel,axis=1)>0
            if not ok.any():break
            ts.append(voxel[ok].mean(axis=0,dtype=np.float64));coverage.append(int(ok.sum()))
        if len(ts)!=len(keys):continue
        y=np.array(ts).T;y-=X@np.linalg.lstsq(X,y,rcond=None)[0]
        y=sosfiltfilt(sos,y,axis=0).T
        fc=np.corrcoef(y);assert np.isfinite(fc).all()
        np.fill_diagonal(fc,0)
        fp=folder/(atlas+'.fc.npy');tp=folder/(atlas+'.timeseries.npy')
        np.save(fp,fc.astype('float32'));np.save(tp,y)
        replay=np.load(tp);replay-=replay.mean(axis=1,keepdims=True);replay/=np.linalg.norm(replay,axis=1,keepdims=True)
        idx=np.triu_indices(len(keys),1);assert abs((replay@replay.T)[idx]-np.load(fp)[idx]).max()<1e-6
        passed[atlas]=dict(**ev,fc_sha256=sha(fp),ts_sha256=sha(tp),min_valid_voxels=min(coverage))
    if not passed:raise ValueError('neither atlas passed coverage and FC checks')
    assert list(files.rglob(r['person']+'.html'))
    return dict(pipeline='fMRIPrep 21.0.1 volume-only',fc=passed,frames=n,tr=tr,
                source_bold_sha256=sha(Path(r['bold'])),source_t1_sha256=sha(Path(r['t1'])),
                confound_columns=cols,source_preprocessed_sha256=sha(bold))

def installed_license():
    # Explicitly supplied lab/user path only. Never print, copy or hash the key.
    pref=BASE/'authorized_license.path'
    candidates=[os.environ.get('FS_LICENSE'),str(Path.home()/'.freesurfer/license.txt')]
    if pref.is_file():candidates.insert(0,pref.read_text().strip())
    return next((Path(v) for v in candidates if v and Path(v).is_absolute() and Path(v).is_file() and os.access(v,os.R_OK)),None)

def known_names():
    ids=set()
    for path in ('processed/fmri/processed_corr_mat','intermediate/fmri','processed/fmri/processed_ts'):
        for entry in (BIDS/path).iterdir():
            m=re.search(r'sub-(\d+)',entry.name)
            if m:ids.add(int(m[1]))
    return ids

def scan_size(row):
    # Headers only; cover native anatomical registration and BOLD resampling.
    anat = nib.load(row['t1']).shape
    bold = nib.load(row['bold']).shape
    return [math.prod(anat[:3]), math.prod(bold[:3]), bold[3]]


def memory_budget(size, site_profiles):
    comparable = [p['peak_gib'] for p in site_profiles
                  if all(a <= b for a, b in zip(size, p['size']))]
    if not comparable:
        return 13
    return min(13, max(8, math.ceil(1.5 * max(comparable) + 1)))


def record_peak(row, started):
    group = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]
    peak = Path('/sys/fs/cgroup') / group.lstrip('/') / 'memory.peak'
    if peak.is_file():
        dump(RUN/'private'/row['person']/'resource.json',
             dict(site=row['site'], size=scan_size(row), peak_gib=int(peak.read_text())/2**30,
                  seconds=round(time.monotonic()-started)))


def one(person):
    started = time.monotonic()
    rows={r['person']:r for r in eligible()};r=rows[person];folder=RUN/'private'/person
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'receipt.json').exists():return
    license_path=installed_license()
    assert license_path is not None
    if not (folder/'workflow.ok').exists():
        prepare(r,folder,license_path);(folder/'workflow.ok').touch()
    record=extract(r,folder);dump(folder/'receipt.json',record)
    scratch=folder/'work'
    if scratch.is_dir() and not scratch.is_symlink() and scratch.resolve().parent==folder.resolve():shutil.rmtree(scratch)
    record_peak(r, started)

def pilot_compare():
    baseline=FC/'abide2_paired_prep_v1'
    if not (baseline/'pairs.private.json').is_file():return
    panel=read(baseline/'pairs.private.json');people=[]
    for ref in panel:
        p=RUN/'private'/ref['person'];f=p/'receipt.json'
        if not f.is_file():return
        rep=read(f)
        if set(rep['fc'])!={'AAL116','CC200'}:return
        people.append(dict(person=ref['person'],bold_sha256=rep['source_bold_sha256'],t1_sha256=rep['source_t1_sha256'],
            frames=rep['frames'],tr=rep['tr'],fc={k:dict(path=str(p/(k+'.fc.npy')),sha256=v['fc_sha256'],ledger_sha256=v['ledger_sha256'],template_sha256=v['volume_sha256']) for k,v in rep['fc'].items()}))
    doc=dict(fmriprep_version='21.0.1',output_space='MNI152NLin6Asym:res-2',postprocessing_script_sha256=sha(Path(__file__)),
             denoising_specification='24 motion, 5 combined aCompCor, global, quadratic trend, 0.01–0.1 Hz SOS',people=people)
    bundle=RUN/'private/paired_derivative_receipt.json';dump(bundle,doc)
    subprocess.run([sys.executable,str(baseline/'code/compare.py'),str(bundle)],check=True)

def main():
    os.umask(0o077);RUN.mkdir(exist_ok=True);(RUN/'private').mkdir(exist_ok=True);(RUN/'private').chmod(0o700)
    if len(sys.argv)>1:
        assert sys.argv[1]=='one' and len(sys.argv)==3
        one(sys.argv[2]);return
    lock=(RUN/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=eligible()
    pilots=[r['person'] for r in read(OLD/'private/pilot.json') if r['dataset']=='ABIDE-II']
    rows.sort(key=lambda r:(0,pilots.index(r['person'])) if r['person'] in pilots else (1,r['person']))
    assert len(rows)==686
    def status(stage,**fields):dump(RUN/'status.json',dict(stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S %z'),eligible=len(rows),**fields))
    while True:
        image=(BASE/'runtime/oci.ready').is_file();licensed=installed_license() is not None
        if image and licensed:break
        status('waiting_for_runtime',image_ready=image,authorized_license_path_ready=licensed);time.sleep(30)
    pending = list(rows)
    active = {}
    done = held = 0
    failures = []
    # Each active job is charged its unconsumed hard limit until it exits.
    reserve_gib = 8
    slots = ('0-5', '6-11', '12-17', '18-23')
    profiles = {}
    for row in rows:
        folder = RUN/'private'/row['person']
        if (folder/'receipt.json').is_file() and (folder/'resource.json').is_file():
            profiles.setdefault(row['site'], []).append(read(folder/'resource.json'))
    cgroup = subprocess.check_output(['systemctl','--user','show','app.slice','-p','ControlGroup','--value'],text=True).strip()
    accepted_before = any((RUN/'private'/r['person']/'receipt.json').is_file() for r in rows)
    import uuid
    while pending or active:
        for slot, (proc, row, unit, limit_gib) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            del active[slot]
            if code or not (RUN/'private'/row['person']/'receipt.json').is_file():
                failures.append(dict(site=row['site'], exitcode=code))
            else:
                accepted_before = True
                done += 1
                profile = RUN/'private'/row['person']/'resource.json'
                if profile.is_file():
                    profiles.setdefault(row['site'], []).append(read(profile))
                if row['person'] in pilots:
                    pilot_compare()
        meminfo = Path('/proc/meminfo').read_text().splitlines()
        avail = int(next(x for x in meminfo if x.startswith('MemAvailable:')).split()[1]) / 2**20
        for _, _, unit, limit_gib in active.values():
            # The kernel already deducted actual resident memory from MemAvailable.
            # Only credit anonymous resident memory (page cache may be reclaimable).
            stat = Path('/sys/fs/cgroup') / cgroup.strip('/') / unit / 'memory.stat'
            anon = 0
            if stat.is_file():
                anon = int(dict(line.split() for line in stat.read_text().splitlines())['anon'])
            avail -= max(0, limit_gib - anon / 2**30)
        disk = shutil.disk_usage(BASE).free / 2**30
        for slot, cpus in enumerate(slots):
            if failures or not pending or slot in active:
                continue
            if active and not accepted_before:
                break
            if disk < 90 + 15*(1+len(active)) or os.getloadavg()[0] > 32:
                break
            while pending:
                row = pending[0]
                if (RUN/'private'/row['person']/'receipt.json').exists():
                    done += 1
                    pending.pop(0)
                elif int(row['person'][4:]) in known_names():
                    held += 1
                    pending.pop(0)
                else:
                    break
            else:
                break
            limit_gib = memory_budget(scan_size(row), profiles.get(row['site'], []))
            if avail < reserve_gib + limit_gib:
                break
            pending.pop(0)
            unit = 'abide2-fmr-' + uuid.uuid4().hex + '.scope'
            cmd = ['systemd-run','--user','--slice=app.slice','--scope','--quiet','--unit',unit,
                   f'--property=MemoryMax={limit_gib}G','--property=MemorySwapMax=0','nice','-n','15',
                   'ionice','-c','3','taskset','-c',cpus,sys.executable,str(Path(__file__).resolve()),
                   'one',row['person']]
            env = {**os.environ, 'FMR_BUDGET_GIB': str(limit_gib)}
            active[slot] = (subprocess.Popen(cmd, env=env), row, unit, limit_gib)
            avail -= limit_gib
        status('failed_requires_review' if failures else 'processing' if active else 'waiting_for_resources',
               completed=done, failed=len(failures), errors=failures, active=len(active),
               existing_product_names_held_for_review=held, remaining=len(pending), max_parallel=len(slots),
               active_budgets_gib=[job[3] for job in active.values()])
        if failures and not active:
            return 1
        if pending or active:
            time.sleep(15)
    status('finished',completed=done,failed=0,existing_product_names_held_for_review=held)
    return 0
if __name__=='__main__':sys.exit(main())
