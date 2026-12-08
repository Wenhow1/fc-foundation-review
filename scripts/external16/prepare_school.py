"""Stage only the approved task 16 test inputs and matched ROI time-series sources."""
import csv
import hashlib
import gzip
import json
import os
from pathlib import Path
import re
import sys
import shutil
import struct
import xml.etree.ElementTree as ET
import tempfile

import numpy as np

ROOT = Path('/data2/project-user/neurostorm_2d/fc_foundation')
LIB = Path('/data/data_repo/FC_dataset')
OUT = ROOT / 'task16-external'


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open() as file:
        return list(csv.DictReader(file, delimiter='\t'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_npz(path, **arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        np.savez(temp, **arrays)
        temp.flush()
        with open(temp.name, 'rb') as src, path.with_suffix('.partial').open('wb') as dest:
            while block := src.read(1 << 20):
                dest.write(block)
        path.with_suffix('.partial').replace(path)


def ident(key):
    ds, pid = key.split('/', 1)
    if ds in ('ADHD-200', 'ABIDE-I', 'ABIDE-II'):
        return ('ABIDE' if ds.startswith('ABIDE') else ds, str(int(pid.removeprefix('sub-'))))
    return ds, pid.removeprefix('sub-')


def official_rosters():
    split = ROOT / 'task6/split-design'
    frozen = read(split / 'Clean+ABCD.json')['people']
    development = [k for keys in read(split / 'development.json').values() for k in keys]
    nyu_file = ROOT / 'sealed1125/code/adhd_200_216.tsv'
    nyu = table(nyu_file)
    assert len(nyu) == 216 and {r['site'] for r in nyu} == {'NYU'}
    legacy = read(ROOT / 'stage1_scale_20261111/run/split.private.json')
    hcp = sorted(map(tuple, legacy['test']))
    assert len(hcp) == 73 and {ds for ds, _ in hcp} == {'A02'}
    assert not (set(hcp) & set(map(tuple, legacy['train'] + legacy['validation'])))
    tests = {t: [r['key'] for r in rows] for t, rows in read(split / 'site-tests.json').items()}
    tests['nyu'] = ['ADHD-200/' + r['participant_id'] for r in nyu]
    tests['hcp'] = ['HCP-Aging/' + pid for _, pid in hcp]
    used = set(map(ident, frozen + development + read(ROOT / 'task6/private/validation.json')))
    for t, keys in tests.items():
        assert len(keys) == len(set(map(ident, keys))) == dict(asd=160, adhd=127, sz_pooled=127, nyu=216, hcp=73)[t]
        assert not (used & set(map(ident, keys))), f'External overlap: {t}'
    return tests, nyu, hcp


def hcp_labels(row):
    with Path(row['path']).open('rb') as file:
        assert struct.unpack('<i', file.read(4)) == (540,)
        file.seek(544)
        length, code = struct.unpack('<ii', file.read(8))
        assert code == 32
        root = ET.fromstring(file.read(length - 8).rstrip(b'\0'))
    axes = {}
    for element in root.findall('./Matrix/MatrixIndicesMap'):
        labels = [entry.attrib['Name'] for entry in element.findall('Parcel')]
        for axis in element.attrib['AppliesToMatrixDimension'].split(','):
            axes[int(axis)] = labels
    assert axes[0] == axes[1] and len(axes[0]) == row['nodes']
    return axes[0]


def prepare_hcp(path, hcp):
    shape = {116, 246, 349, 379, 416}
    anchor = tuple(read(ROOT / 'stage1_scale_20261111/run/split.private.json')['validation'][0])
    selected = set(hcp) | {anchor}
    blocks = {}
    manifest = ROOT / 'hcp_qc_20261110/reports/matrix_checks.jsonl'
    with manifest.open() as file:
        for line in file:
            r = json.loads(line)
            key = r['dataset_id'], r['subject_id']
            if key not in selected or not r['numeric_candidate']:
                continue
            scan = Path(r['scan_directory']).name
            if scan not in ('rfMRI_REST1', 'rfMRI_REST2'):
                continue
            slot = key, scan, int(r['nodes'])
            assert slot not in blocks
            blocks[slot] = r
    parcels = {n: hcp_labels(blocks[(anchor, 'rfMRI_REST1', n)]) for n in shape}
    for i, key in enumerate(hcp):
        pair = [blocks[(key, scan, n)] for scan in ('rfMRI_REST1','rfMRI_REST2') for n in sorted(shape)]
        assert all(r['labels_match'] for r in pair)
        data = {'ids': np.array(key), 'atlases': np.array([r['atlas'] for r in pair[:5]])}
        for s, r in enumerate(pair):
            n = r['nodes']
            assert r['atlas'] == pair[s % 5]['atlas'] and hcp_labels(r) == parcels[n]
            x = np.loadtxt(r['txt_path'], dtype=np.float32)
            assert x.shape == (n, n) and np.isfinite(x).all() and np.max(abs(x-x.T)) < 1e-6
            data[f'{s//5}_{n}'] = x
        atomic_npz(path / f'hcp-{i:03d}.npz', **data)


def candidates(tests, nyu, destination):
    person = {ident(k): k for subset in ('asd', 'adhd', 'sz_pooled') for k in tests[subset]}
    mapping = {}
    paths = (
        ('ABIDE-I', 'AAL116', LIB/'ABIDE/processed_aal116', '*TS.npy', r'_(\d+)_TS'),
        ('ABIDE-I', 'CC200', ROOT/'wm_maps_subcortical_20261117/private/cc200', '*.npy', r'_(\d+)\.npy'),
        ('ADHD-200', 'Power264', LIB/'ADHD-200/fmri/raw/Processed_ADHD_Power', '*TS.npy', r'[-_](\d+)_session'),
        ('COBRE', 'Power264', LIB/'COBRE/fmri_conn/processed_ts', '*TS.npy', r'(A\d+)_ses'),
    )
    for ds, atlas, directory, pattern, expression in paths:
        for p in sorted(directory.glob(pattern)):
            m = re.search(expression, p.name)
            key = person.get(ident(f'{ds}/{m[1]}')) if m else None
            if key is None:
                continue
            token = hashlib.sha256((key + atlas + p.name).encode()).hexdigest()
            name = 'ts-' + token + '.npy'
            dest = destination / name
            if not dest.exists():
                np.save(dest, np.load(p, allow_pickle=False).astype('float32'), allow_pickle=False)
            mapping.setdefault(key, {}).setdefault(atlas, []).append(name)
    for r in nyu:
        directory = LIB / 'ADHD-200/fmri/raw/Processed_ADHD_Power'
        matches = sorted(directory.glob(r['file_id'] + '_session_*_rest_*_power_TS.npy'))
        if not matches:
            raise FileNotFoundError('A registered NYU participant has no Power264 time series')
        # Keep the first run as in the registered sealed evaluation source.
        p = matches[0]
        x = np.load(p, allow_pickle=False)
        if x.ndim != 2 or 264 not in x.shape:
            raise ValueError('A registered NYU view does not have 264 regions')
        r['series'] = 'nyu-' + hashlib.sha256(r['participant_id'].encode()).hexdigest() + '.npy'
        np.save(destination / r['series'], x.astype('float32'), allow_pickle=False)
    return mapping


def supplement(tests,dest):
    # The archived C-PAC source also supplies development-side TG0 AAL116 fallbacks.
    ref=ROOT.parent/'experiments/cpac966_augmentation_20261022/timeseries.npz'
    mapping={}
    wanted={ident(k)[1]:k for k in tests['asd']}
    found=set()
    with np.load(ref,allow_pickle=False) as source:
        for series in source.files:
            fields=re.findall(r'\d{4,}',series)
            key=wanted.get(str(int(max(fields,key=len)))) if fields else None
            if key is None or key in found:
                continue
            x=source[series]
            if x.ndim!=2 or 116 not in x.shape or not np.isfinite(x).all():
                continue
            found.add(key)
            name='cpac-'+hashlib.sha256(key.encode()).hexdigest()+'.npy'
            np.save(dest/name,x.astype('float32'),allow_pickle=False)
            mapping[key]={'AAL116':[name]}
    return mapping


def restored_aal(tests, dest):
    folder=ROOT/'abide_person_inventory_20261111'
    held={ident(k)[1]:k for k in tests['asd']}
    mapping={}
    with gzip.open(folder/'history.csv.gz','rt',encoding='utf-8-sig') as file:
        for row in csv.DictReader(file):
            identifier=str(int(row['subject_id']))
            if identifier not in held or row['pipeline']!='cpac' or row['strategy']!='filt_noglobal':
                continue
            # The inventory's restored FCs are bound to these official .1D bytes.
            path=folder/'restored'/(row['subject_id']+'.1D')
            if not path.is_file():
                continue
            assert sha(path)==row['roi_sha256']
            x=np.loadtxt(path)
            assert x.shape==(int(row['frames']),116)
            key=held[identifier]
            name='restored-'+hashlib.sha256(key.encode()).hexdigest()+'.npy'
            np.save(dest/name,x.astype('float32'),allow_pickle=False)
            mapping[key]={'AAL116':[name]}
    return mapping


def main():
    os.umask(0o077)
    tests, nyu, hcp = official_rosters()
    dest = OUT / sys.argv[1]
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    if sys.argv[1] == 'hcp':
        prepare_hcp(dest, hcp)
        manifest = {'people': tests['hcp']}
        shutil.copyfile(ROOT / 'sealed1125/private/hcp_baselines.npz', dest / 'train-reference.npz')
    elif sys.argv[1]=='supplement':
        manifest={'sources':supplement(tests,dest)}
    elif sys.argv[1]=='restored':
        manifest={'sources':restored_aal(tests,dest)}
    else:
        manifest = {'nyu': nyu, 'sources': candidates(tests, nyu, dest)}
    manifest['sha256'] = {p.name: sha(p) for p in sorted(dest.glob('*.np[yz]'))}
    temp = dest / 'manifest.next'
    temp.write_text(json.dumps(manifest, allow_nan=False))
    temp.replace(dest / 'manifest.private.json')
    print(sys.argv[1], 'payloads', len(manifest['sha256']), flush=True)


if __name__ == '__main__':
    main()
