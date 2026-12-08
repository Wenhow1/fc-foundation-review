"""Freeze HCP REST1/2 pair membership, parcel order and FC bytes before fitting."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import struct
import xml.etree.ElementTree as ET
import numpy as np
import torch
from cache_stage3 import audited_views
from cross_scan_anchor import read,sha
from fcfoundation.data import validate_fc
from fcfoundation.training import atomic_checkpoint, atomic_json, data_digest, digest, masks_for


def labels(row):
    with open(row['path'],'rb') as handle:
        assert struct.unpack('<i',handle.read(4))==(540,)
        handle.seek(544)
        size,code=struct.unpack('<ii',handle.read(8))
        assert code==32
        root=ET.fromstring(handle.read(size-8).rstrip(b'\0'))
    axes={}
    for item in root.findall('./Matrix/MatrixIndicesMap'):
        names=[entry.attrib['Name'] for entry in item.findall('Parcel')]
        for axis in item.attrib['AppliesToMatrixDimension'].split(','):
            axes[int(axis)]=names
    assert axes[0]==axes[1] and len(axes[0])==row['nodes']
    return axes[0]


def freeze(base,out):
    qc=base/'hcp_qc_20261110/reports'
    former=base/'glasser_matched_epoch10_20261112'
    cfg=read(base/'stage3_fusion_20261111/configs/stage3_fusion.json')
    cache=torch.load(base/'stage4_ofat_20261111/fc.private.pt',weights_only=False,mmap=True)
    assert cache['split_sha256']==cfg['split_sha256']
    split=read(base/'stage1_scale_20261111/run/split.private.json')
    assert digest(split)==cfg['split_sha256']
    people={tuple(p['subject_key']):p for part in ('train','validation') for p in cache[part]}
    train=set(map(tuple,split['train']))
    val=set(map(tuple,split['validation']))
    assert len(train)==1668 and len(val)==72 and len(people)==1740 and set(people)==train|val
    assert set(people).isdisjoint(map(tuple,split['test']))
    assert sha(qc/'eligible_subject_manifest.tsv')==cfg['manifest_sha256']
    with (qc/'eligible_subject_manifest.tsv').open() as f:
        manifest={(r['dataset_id'],r['subject_id']):r for r in csv.DictReader(f,delimiter='\t') if (r['dataset_id'],r['subject_id']) in people}
    scans=audited_views(qc/'matrix_checks.jsonl',set(people))
    pairs=[]
    payload=[]
    orders={}
    val2={tuple(p['subject_key']):p for p in cache['second']}
    for key,person in people.items():
        src=person['scan_directory']
        assert src==manifest[key]['scan_directory']
        others=set(scans[key])-{src}
        if not others:
            assert key in train
            continue
        dst,=others
        assert Path(src).name=='rfMRI_REST1' and Path(dst)==Path(src).with_name('rfMRI_REST2')
        assert sorted(scans[key][dst])==sorted(scans[key][src])==cfg['nodes']
        views=[]
        sources=[]
        for j,v in enumerate(person['views']):
            n=len(v['fc'])
            a,b=scans[key][src][n],scans[key][dst][n]
            assert a['atlas']==b['atlas']==v['atlas_id']
            axis=labels(a)
            assert axis==labels(b)
            token=digest(axis)
            assert orders.setdefault(v['atlas_id'],token)==token
            fc=np.loadtxt(b['txt_path'],dtype=np.float32)
            validate_fc(fc,n)
            tensor=torch.from_numpy(fc)
            if key in val:
                ref=val2[key]['views'][j]
                assert ref['atlas_id']==v['atlas_id'] and torch.equal(ref['fc'],tensor)
            views.append({'atlas_id':v['atlas_id'],'fc':tensor})
            sources.append([v['atlas_id'],a['txt_path'],b['txt_path'],token])
        if key in train:
            pairs.append({'key':key,'views':sources})
            payload.append({'subject_key':key,'views':views})
        if len(pairs)%250==0 and key in train:
            print('paired',len(pairs),flush=True)
    assert len(pairs)==1593 and len(val2)==72
    keys=[r['key'] for r in pairs]
    first=[people[k] for k in keys]
    assert len(set(keys))==1593
    ctx=read(former/'hcp/context.json')
    masks=masks_for(cache['validation'],ctx['config'],'validation')
    mask_sha=hashlib.sha256(b''.join(m.numpy().tobytes() for row in masks for m in row)).hexdigest()
    assert mask_sha==read(former/'hcp/progress.json')['validation_mask_sha256']
    atomic_json(out/'pairs.private.json',pairs)
    atomic_checkpoint(out/'train_rest2.private.pt',payload)
    atomic_json(out/'freeze.json',{'preregistration':'413d982614828ee9d49a3fa65f9b84954b991e32','train_n':len(keys),'validation_n':len(val2),
        'train_by_cohort':{k:sum(p[0]==k for p in keys) for k in ('A01','A02')},'ordered_keys_sha256':digest(keys),
        'input_sha256':{k:data_digest(v) for k,v in [('paired_rest1',first),('paired_rest2',payload),('validation_rest1',cache['validation']),('validation_rest2',cache['second'])]},
        'private_manifest_sha256':sha(out/'pairs.private.json'),'split_sha256':cfg['split_sha256'],'atlas_order_sha256':orders,
        'mask_sha256':mask_sha,'epoch0_sha256':sha(former/'hcp/epoch_000.pt'),'bootstrap_seed':11,'bootstrap_replicates':10000})
    print('frozen',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    freeze(*map(Path,sys.argv[1:]))
