"""Read existing directory ledgers, bounded headers and phenotype schemas on the school host."""
import csv
import gzip
import json
import os
from pathlib import Path
import re
import struct
import sys

ROOT=Path('/data2/project-user/neurostorm_2d/fc_foundation')
LEDGER=ROOT/'task6/disk1-access-1204'
DIAG=re.compile(r'(^dx(_|$)|diagnos|disease_status|clinical_status|patient_status|case_control|disorder)',re.I)
GROUP=re.compile(r'^(group|cohort|group_id|group_label|condition)$',re.I)
GROUP_CUE=re.compile(r'\b(ASD|ADHD|AUTISM|SCHIZOPHRENIA|SCHIZOAFFECTIVE|MDD|DEPRESS(?:ED|ION|IVE)|BIPOLAR|ANXIETY|PSYCHOSIS|STROKE|PATIENT|CLINICAL)\b',re.I)
CTRL=re.compile(r'\b(CONTROL|CTLS?|CN|TC|TDC|TD|HC|NC|HC[12]|HEALTHY|NORM(?:AL)?|NON[- ]?DEPRESS(?:ED|ION)|NEUROTYPICAL)\b',re.I)
BOLD=re.compile(r'(?:^|[_-])(?:bold|restingstate|func[_-]preproc).*\.nii(?:\.gz)?$',re.I)
META_NAMES=re.compile(r'participants|phenotyp|diagnos|demograph|subject.?list|clinical|patient.?info|subjects|^labels?$|^dx$',re.I)


def header(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rb') as f:
        h=f.read(160)
    for order in ('<','>'):
        size=struct.unpack_from(order+'i',h)[0]
        if size==348:
            d=struct.unpack_from(order+'8h',h,40)
        elif size==540:
            d=struct.unpack_from(order+'8q',h,16)
        else:
            continue
        return d[0]>=4 and d[4]>1
    return False


def from_ledgers(path):
    if len(path.parts)<3 or path.parts[1]!='disk1':
        return []
    file=LEDGER/(path.parts[2]+'.dirs.jsonl')
    if not file.is_file():
        return []
    found=[]
    root=path.relative_to('/disk1').as_posix()
    with file.open() as f:
        for line in f:
            rel,bits=json.loads(line)
            if rel.startswith(root+'/') and Path(rel).name in ('func','functional') and not bits.get('dirs_denied'):
                found.append(Path('/disk1')/rel)
                if len(found)>=24:
                    break
    return found


def top_dirs(root):
    keep=[root]
    for p in list(root.iterdir()):
        if len(keep)>=24:
            break
        if p.is_dir() and not p.is_symlink() and not p.name.startswith(('.', 'sub-', 'ses-')):
            keep.append(p)
            if p.name.casefold() in ('bids','raw-bids','data','metadata','meta','rawdata','fmri'):
                for q in list(p.iterdir())[:20]:
                    if q.is_dir() and not q.name.startswith(('.', 'sub-', 'ses-')):
                        keep.append(q)
    return keep


def descriptors(table,sidecar=None):
    try:
        with table.open(encoding='utf-8-sig',errors='replace') as f:
            reader=csv.DictReader(f,delimiter='\t' if table.suffix.lower()=='.tsv' else ',')
            rows=list(reader)
            fields=reader.fieldnames or []
    except (OSError,csv.Error):
        return None
    direct=[k for k in fields if DIAG.search(k)]
    explicit=[k for k in direct if any((row.get(k,'') or '').strip().lower() not in ('','n/a','na','nan','none','-9999') for row in rows)]
    if explicit:
        return dict(evidence=table.name,fields=explicit[:6],kind='diagnostic_field')
    group=[k for k in fields if GROUP.match(k)]
    descriptions={}
    if sidecar and sidecar.is_file() and sidecar.stat().st_size<1000000:
        try:
            descriptions=json.loads(sidecar.read_bytes())
        except (ValueError,OSError):
            pass
    for k in group:
        values=[row.get(k,'') or '' for row in rows]
        canonic=' '.join(str(v) for v in descriptions.get(k,{}).values()) if isinstance(descriptions.get(k),dict) else ''
        if (any(GROUP_CUE.search(v) and not CTRL.search(v) for v in values) and any(CTRL.search(v) for v in values)) or (
                any(v.strip().lower() not in ('','n/a','na','nan') for v in values)
                and GROUP_CUE.search(canonic) and CTRL.search(canonic)):
            return dict(evidence=table.name,fields=[k],kind='diagnostic_groups')
    if group:
        return dict(evidence=table.name,fields=group[:3],kind='groups_unverified')
    return None


def inspect(path):
    if path.name in ('ABIDE','ABIDE2'):
        return dict(sources=[],labels=[],note='existing project evidence only')
    try:
        roots=top_dirs(path)
    except OSError:
        return dict(sources=[],labels=[],note='root metadata access unavailable')
    locations=from_ledgers(path)
    for base in roots:
        for subject in sorted(base.glob('sub-*'))[:4]:
            locations.extend([subject/'func',*(p/'func' for p in sorted(subject.glob('ses-*'))[:3])])
    roots=list(dict.fromkeys(roots+[a for d in locations for a in d.parents if path in (a,*a.parents)][:50]))
    sources=set()
    attempted=0
    for directory in list(dict.fromkeys(locations))+roots:
        if attempted>=18 or len(sources)==2:
            break
        try:
            for file in directory.iterdir():
                if not BOLD.search(file.name):
                    continue
                attempted+=1
                try:
                    if header(file):
                        context=' '.join(map(str,file.parts)).lower()
                        if any(marker in context for marker in ('desc-preproc','preproc_bold','bold_space-','fmri_preproc','desc-clean')):
                            sources.add('preprocessed')
                        elif any(marker in context for marker in ('/derivatives ','_derivatives ','fmriprep ','processed ')):
                            sources.add('provenance_unverified')
                        else:
                            sources.add('raw')
                        break
                except (OSError,struct.error,ValueError):
                    pass
                if attempted>=18:
                    break
        except OSError:
            continue
    labels=[]
    for directory in roots:
        try:
            for table in directory.iterdir():
                if table.suffix.lower() in ('.csv','.tsv') and META_NAMES.search(table.name) and table.is_file():
                    if table.stat().st_size>8_000_000:
                        continue
                    note=descriptors(table,table.with_suffix('.json'))
                    if note and note not in labels:
                        labels.append(note)
        except OSError:
            continue
    return dict(sources=sorted(sources),header_attempts=attempted,labels=labels)


if __name__=='__main__':
    print(json.dumps({row['key']:inspect(Path(row['path'])) for row in json.load(sys.stdin)},ensure_ascii=False))
