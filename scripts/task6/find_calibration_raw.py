"""Read-only, roster-specific inventory. Output only counts and directory roots."""
from pathlib import Path
import os,re,json,zipfile,collections
people={int(s) for s in json.loads((Path(__file__).parent/'recipe20/roster.json').read_text())}
sites=['Caltech','CMU','KKI','Leuven','MaxMun','NYU','OHSU','Olin','Pitt','SBL','SDSU','Stanford','Trinity','UCLA','UM','USM','Yale']
def modality(s):
    name=s.rsplit('/',1)[-1].lower()
    if not name.endswith(('.nii','.nii.gz','.dcm')):return None
    if any(w in s.lower() for w in ('derivatives','func_preproc','func_minimal','_space-','_desc-','brainmask','/template','mni152','/qc/')):return None
    if 't1w' in name or name in ('anat.nii.gz','mprage.nii.gz'):return 'T1'
    if '_bold.' in name or name in ('rest.nii.gz','rest_1.nii.gz','func.nii.gz'):return 'BOLD'
def participant(s):
    return {int(x) for x in re.findall(r'(?<![0-9])[0-9]{5,8}(?![0-9])',s)} & people
def check(s,found):
    kind=modality(s)
    if kind:
        for pid in participant(s):found[pid].add(kind)
roots=['/data/data_repo/FC_dataset/ABIDE','/data2/project-user/neurostorm_2d','/home/project-user/neurostorm_2d','/mnt/mydisk']
ignored={'.git','site-packages','__pycache__','node_modules','work','envs','.venv','ABIDE2','abide2_fmriprep_admission','abide2_paired_prep_v1'}
for r in roots:
    found=collections.defaultdict(set);unopened=[];archives=[];ambiguous=0;denied=[]
    for folder,ds,fs in os.walk(r,followlinks=False,onerror=lambda e:denied.append(e.errno)):
        ds[:]=[d for d in ds if d not in ignored]
        for f in fs:
            p=Path(folder)/f;name=str(p)
            check(name,found)
            if not any(w in name.lower() for w in ('abide','rawdata','bids','autism')):continue
            if f.endswith('.zip'):
                try:
                    with zipfile.ZipFile(p) as z:
                        for entry in z.namelist():check(entry,found)
                    archives.append(f)
                except (OSError,zipfile.BadZipFile):unopened.append(f)
            elif f.endswith(('.tgz','.tar.gz','.tar','.7z','.tar.zst')):unopened.append(f)
    print(json.dumps(dict(root=r,t1=sum('T1'in v for v in found.values()),bold=sum('BOLD'in v for v in found.values()),paired=sum(len(v)==2 for v in found.values()),zip_members_checked=len(archives),other_archive_count=len(unopened),unopened_names=sorted(set(re.sub(r'\d{5,}','ID',f) for f in unopened))[:40],inaccessible_directories=len(denied))),flush=True)
