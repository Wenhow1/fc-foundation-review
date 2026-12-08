"""Build person/atlas manifests on the server; keep private manifests outside git."""
import csv
import gzip
import hashlib
import json
import re
import struct
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.io import loadmat

S=Path('/data/data_repo/FC_dataset')
F=Path('/data2/project-user/neurostorm_2d/fc_foundation')
OUT=Path('corpus')
OUT.mkdir(exist_ok=True)
sizes={'Schaefer116':116,'BN246':246,'Gordon349':349,'Glasser379':379,'Schaefer416':416,
       'AAL116':116,'CC200':200,'Power264':264,'Glasser360':360}
accepted={}
rejected=Counter()


def readtab(p,sep=','):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=sep))


def write(p,rows,keys):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,keys,delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


split=json.loads((F/'stage1_scale_20261111/run/split.private.json').read_text())
aliases={'A01':'HCP-YA','A02':'HCP-Aging'}
hold=Path('configs/holdouts')
ab_ids={str(int(r['participant_id'])) for r in readtab(hold/'abide_ii_210.tsv','\t')}
hd_ids={str(int(r['participant_id'])) for r in readtab(hold/'adhd_200_216.tsv','\t')}
denies={'ABIDE-II_210':{('ABIDE',i) for i in ab_ids},'ADHD_216':{('ADHD-200',i) for i in hd_ids}}
for k in ('validation','test'):
    denies['HCP_'+k]={(aliases[a],i) for a,i in split[k]}
assert [len(v) for v in denies.values()]==[210,216,72,73]
forbidden=set.union(*denies.values())


def idkey(ds,i): return ('ABIDE' if ds in ('ABIDE-I','ABIDE-II') else ds,i)


def add(ds,i,a,path,locator='',fmt='Pearson r',frames='',tr='',source='',qc='numeric',motion=''):
    assert a in sizes and idkey(ds,i) not in forbidden and path.is_file()
    key=(ds,i,a)
    if key not in accepted:
        accepted[key]=dict(dataset=ds,person_id=i,atlas=a,path=str(path),locator=locator,format=fmt,
                           frames=frames,TR_s=tr,source=source,qc=qc,external_qc=motion)


def check(a,n):
    if a.shape!=(n,n):return 'shape'
    if not np.isfinite(a).all():return 'nonfinite'
    if np.max(abs(a-a.T))>1e-5 or np.max(abs(a))>1.00001:return 'asymmetry_or_range'
    if np.any(np.count_nonzero(abs(a)>1e-12,axis=1)<=1):return 'empty_node'
    return ''


def inspect(ds,i,a,path,ts=None,source='',tr='',array=None,frames='',locator='',motion=''):
    assert idkey(ds,i) not in forbidden
    if (ds,i,a) in accepted:return
    value=np.load(path,mmap_mode='r',allow_pickle=False) if array is None else array
    bad=check(value,sizes[a])
    if ts and ts.is_file():
        seq=np.load(ts,mmap_mode='r',allow_pickle=False)
        if seq.shape[0]!=sizes[a] and seq.shape[1]==sizes[a]:seq=seq.T
        if seq.shape[0]!=sizes[a] or not np.isfinite(seq).all() or np.any(np.ptp(seq,axis=1)==0):bad=bad or 'invalid_TS'
        else:frames=seq.shape[1]
    if bad:rejected[(ds,a,bad)]+=1;return
    add(ds,i,a,path,source=source,frames=frames,tr=tr,locator=locator,motion=motion)


def bids_tr(d,identifier):
    files=list((d/identifier).glob('**/*task-rest*_bold.json'))
    values=sorted({str(json.loads(p.read_text()).get('RepetitionTime','')) for p in files}-{''})
    return '|'.join(values)


# Filter official split before selecting any person-level imaging path.
allowed={(aliases[a],i) for a,i in split['train']}
for r in readtab(F/'hcp_qc_20261110/reports/eligible_subject_manifest.tsv','\t'):
    ds=aliases[r['dataset_id']];i=r['subject_id']
    if (ds,i) not in allowed:continue
    paths={**json.loads(r['core_fc_paths']),**json.loads(r['additional_numeric_pass_paths'])}
    for a in list(sizes)[:5]:
        path=Path(paths[str(sizes[a])]);add(ds,i,a,path,source='Tijhuis',qc='existing label+numeric QC',
            tr='0.72' if ds=='HCP-YA' else '0.8',frames='1200/run protocol' if ds=='HCP-YA' else '488/run protocol')
assert len(accepted)==1668*5

# Prefer subject-average variants, then a numeric single AAL run if the average is missing or invalid.
d=S/'HCP/fmri'
for a,folder in [('AAL116','corr_mat_aal_avg'),('Power264','corr_mat_fmri_power'),('AAL116','corr_mat_aal')]:
    for f in sorted((d/folder).glob('*.npy')):
        i=re.search(r'(?<!\d)(\d{6})(?!\d)',f.stem)[1]
        ts=d/'ts_aal'/f.name.replace('.npy','_TS.npy') if folder=='corr_mat_aal' else None
        inspect('HCP-YA',i,a,f,ts,source=folder,tr='0.72 protocol')

inv=F/'abide_person_inventory_20261111'
with gzip.open(inv/'history.csv.gz','rt',encoding='utf-8-sig') as f:
    history={str(int(r['subject_id'])):r for r in csv.DictReader(f) if r['pipeline']=='cpac'}
for r in readtab(inv/'view_sources.private.csv'):
    if r['source'] not in ('PCP_C-PAC','PCP_C-PAC_restored') or r['atlas'] not in ('AAL116','CC200'):continue
    if r['status']!='complete':continue
    i=str(int(r['SUB_ID']));h=history[i]
    assert h['strategy']=='filt_noglobal' and idkey('ABIDE-I',i) not in forbidden
    add('ABIDE-I',i,r['atlas'],Path(r['path']),locator=r['row'],fmt=r['format'],frames=h['frames'],tr=h['reference_TR_seconds'],
        source=r['source'],qc='existing PCP ROI hash + numerical QC',motion='public_functional_any_fail='+h['public_functional_any_fail'])
hd=S/'ADHD-200'
meta={r['FILE_ID']:r for r in readtab(hd/'meta/meta.csv')}
for f in sorted((hd/'fmri/processed').glob('*.npy')):
    r=meta[f.name.split('_session')[0]];i=str(int(r['SCANDIR_ID']))
    if ('ADHD-200',i) in forbidden:continue
    assert r['SITE_NAME']!='NYU'
    tr={'KKI':'2.5','NI':'1.96','OHSU':'2.5','PITT':'1.5','WUSTL':'2.5'}.get(r['SITE_NAME'],'')
    site_dirs={'KKI':'KKI_preproc_filtfix','NI':'NeuroIMAGE','OHSU':'OHSU_preproc_filtfix','PITT':'Pittsburgh','PKU':'Peking_preproc_filtfix','WUSTL':'WashU'}
    rawdir=hd/'fmri/raw'/site_dirs[r['SITE_NAME']]/i.zfill(7)
    nifti=sorted(rawdir.glob('*_session_1_rest_1.nii.gz'))
    frame_info=''
    if len(nifti)==1:
        with gzip.open(nifti[0],'rb') as stream:header=stream.read(348)
        endian='<' if struct.unpack_from('<i',header)[0]==348 else '>'
        assert struct.unpack_from(endian+'i',header)[0]==348
        nframes=struct.unpack_from(endian+'8h',header,40)[4]
        unit=header[123]&56
        delta=struct.unpack_from(endian+'8f',header,76)[4]
        script=rawdir/'preproc.sh'
        scripted=re.search(r'^TR=([0-9.]+)',script.read_text(errors='replace'),re.M) if script.exists() else None
        if scripted:tr=scripted[1]
        elif unit in (8,16,24) and delta>0:tr=str(round(delta*{8:1,16:.001,24:.000001}[unit],6))
        frame_info=f'{nframes} matched rest1 BOLD header'
    inspect('ADHD-200',i,'Power264',f,source='Athena/merged; '+r['SITE_NAME'],tr=tr,frames=frame_info,
            motion='QC_REST_1='+r['QC_REST_1'])

for ds in ('ADNI2','COBRE','SZ_UCLA'):
    if ds=='ADNI2':
        basedir=S/ds/'fmri'; folders=[(a,b+'/processed_corr_mat',b+'/processed_ts') for a,b in [
            ('AAL116','AAL-2.5mm'),('AAL116','AAL-1.5mm'),('AAL116','AAL-4mm'),('Glasser360','Glasser'),('Power264','Power')]]
        bids=S/ds/'raw-bids/ADNI_all'
    else:
        basedir=S/ds/('fmri_conn' if ds=='COBRE' else '');bids=S/ds/'bids'
        folders=[(a,'processed_corr_mat'+s,'processed_ts'+s) for a,s in [('Power264',''),('AAL116','_aal116'),('Glasser360','_glasser360')] if (basedir/('processed_corr_mat'+s)).is_dir()]
    for a,folder,tsdir in folders:
        for f in sorted((basedir/folder).glob('*.npy')):
            i=re.search(r'sub-[A-Za-z\d]+',f.stem)[0]
            inspect(ds,i,a,f,basedir/tsdir/f.name.replace('.npy','_TS.npy'),source=folder,tr=bids_tr(bids,i))

d=S/'individual_standard/A12/source/p2kj7'
clinical={r['ID']:r for r in readtab(d/'clinical.csv')}
for f in sorted((d/'FC').glob('p*_*.csv')):
    i=f.stem.split('_')[0];pilot=clinical[i]['DATASET']=='1'
    inspect('MS-A12',i,'AAL116',f,array=np.loadtxt(f,delimiter=','),source='CONN/OSF',tr='2.2' if pilot else '2.5',
            frames='300 protocol' if pilot else '240 protocol',motion='CONN outliers='+clinical[i]['outliers_V'+f.stem.split('_')[1]])

own=F/'intake_20261110/extracted/A24'
sheet=next(own.rglob('notcentered_DFC_parameters_static_parameters_NFC_demographics.xlsx'))
with zipfile.ZipFile(sheet) as z:
    xml=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    si=ET.fromstring(z.read('xl/sharedStrings.xml')) if 'xl/sharedStrings.xml' in z.namelist() else []
    strings=[''.join(t.itertext()) for t in si]
    def cell(c):return strings[int(c.findtext('{*}v'))] if c.get('t')=='s' else ''.join(c.itertext())
    own_ids={cell(row[0]) for row in xml.findall('.//{*}sheetData/{*}row')[1:]}
assert len(own_ids)==63 and all(re.fullmatch(r'sub-\d+',i) for i in own_ids)
for f in sorted(own.rglob('ROICorrelation_sub-*.mat')):
    i=f.stem.split('_')[1]
    if i not in own_ids:continue
    a=loadmat(f)['ROICorrelation']; ts=loadmat(f.with_name('ROISignals_'+i+'.mat'))['ROISignals']
    assert ts.shape[1]==116 and np.isfinite(ts).all() and (np.ptp(ts,axis=0)>0).all()
    inspect('OWN-A24',i,'AAL116',f,array=a,source='author final 63 IDs',tr='.987',frames=ts.shape[0],locator='ROICorrelation')

records=[accepted[k] for k in sorted(accepted)]
people=sorted({(r['dataset'],r['person_id']) for r in records})
keys={idkey(*p) for p in people}
intersections={k:len(keys & v) for k,v in denies.items()};assert not any(intersections.values())
assert len(keys)==len(people)
write(OUT/'views.private.tsv',records,records[0].keys())
from itertools import groupby
persons=[{'dataset':ds,'person_id':i,'atlases':'|'.join(r['atlas'] for r in rs)}
         for (ds,i),rs in groupby(records,lambda r:(r['dataset'],r['person_id']))]
write(OUT/'people.private.tsv',persons,persons[0].keys())
report=[]
for ds in sorted({p[0] for p in people}|{'ABIDE-II'}):
    counts=Counter(r['atlas'] for r in records if r['dataset']==ds)
    report.append({'dataset':ds,**{a:counts[a] for a in sizes},'any_atlas':sum(s==ds for s,i in people)})
report.append({'dataset':'TOTAL',**{a:sum(r[a] for r in report) for a in sizes},'any_atlas':len(people)})
write(OUT/'counts.tsv',report,report[0].keys())
attrs=[]
for (ds,a),rs in groupby(sorted(records,key=lambda r:(r['dataset'],r['atlas'])),lambda r:(r['dataset'],r['atlas'])):
    rr=list(rs); measured=[int(r['frames']) for r in rr if str(r['frames']).isdigit()]
    trs=sorted({float(v) for r in rr for v in str(r['TR_s']).split('|') if re.fullmatch(r'\d*\.?\d+',v)})
    attrs.append(dict(dataset=ds,atlas=a,n=len(rr),with_measured_frames=len(measured),measured_frame_range=f'{min(measured)}–{max(measured)}' if measured else '',
                      tr_metadata_range=f'{min(trs):g}–{max(trs):g}' if trs else '',unknown_tr=sum(not r['TR_s'] for r in rr)))
write(OUT/'timing.tsv',attrs,attrs[0].keys())
receipt={'distinct_person_keys':len(people),'distinct_person_atlas':len(records),'holdout_intersections':intersections,
    'holdout_sizes':{k:len(v) for k,v in denies.items()},'qc_rejected_files':{'/'.join(k):v for k,v in sorted(rejected.items())},
    'sha256':{str(p):sha(p) for p in [OUT/'views.private.tsv',OUT/'people.private.tsv',hold/'abide_ii_210.tsv',hold/'adhd_200_216.tsv',F/'stage1_scale_20261111/run/split.private.json',sheet]},
    'ABIDE_official_any_fail_people':len({r['person_id'] for r in records if r['dataset']=='ABIDE-I' and r['external_qc'].endswith('=True')})}
(OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print((OUT/'counts.tsv').read_text(),flush=True)
