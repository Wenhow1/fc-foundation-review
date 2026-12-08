"""Recover the registered forced-CC200 endpoint with edge-verified official PCP time series."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
import re
import sys

from run import OUT, cohorts, atlas_fc, worker
import numpy as np

from protocol import digest, read, write
from task18.sources import FetchFailed, Unavailable, get, parser, raw_path

STATUS = OUT/'cc200-review15-status.json'
TOTAL = 874


def bind_file(person, development):
    key = person['key']
    assert re.fullmatch(r'ABIDE-I/\d+', key)
    assert int(person['y']) in (0, 1)
    if development:
        binding = development[key]
        assert binding['site'] == person['site'] and binding['y'] == person['y']
        return binding
    assert person['site'] in ('UM_1', 'YALE')
    # Official PCP uses Yale in the object key, while the cohort label is YALE.
    site = 'Yale' if person['site'] == 'YALE' else person['site']
    return {'file':f"{site}_{int(key.split('/')[1]):07d}"}


def recover(side, row, binding, atlas, reference, upper):
    root = OUT/f'cc200-{side}'
    token = hashlib.sha256(row['key'].encode()).hexdigest()
    filename = 'cc200-'+token+'.npy'
    path, receipt = root/filename, root/(token+'.json')
    if path.is_file() and receipt.is_file():
        data = read(receipt)
        if data['sha256'] == digest(path):
            return 'match', filename, data['delta']
    existing = raw_path(binding, atlas)
    try:
        # The development cache is read-only here. The external data never enter Task 18.
        blob = (existing.read_bytes() if side == 'dev' and existing.is_file()
                else get(binding, atlas, cache_path=root/'official'/f'{token}.1D'))
        x, labels = parser(blob)
    except (FetchFailed,Unavailable) as exc:
        return str(exc), None, None
    if (len(labels) != 200 or (x.std(0) == 0).any()
            or ('frames' in binding and len(x) != binding['frames'])):
        return 'shape_or_constant', None, None
    exact = np.max(np.abs(np.corrcoef(x.T)[upper] - reference))
    if not np.isfinite(exact) or exact > 2e-5:
        return 'FC_mismatch', None, None
    with path.with_suffix('.partial').open('wb') as fh:
        np.save(fh,x,allow_pickle=False)
    path.with_suffix('.partial').replace(path)
    write(receipt,dict(sha256=digest(path),delta=float(exact)))
    return 'match', filename, float(exact)


def main(smoke=False):
    os.umask(0o077)
    with (OUT/'cc200-review15.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'scores/Tangent/asd-cc.json').is_file():
            return
        dev, ext, index, _ = cohorts()
        source = read(OUT.parent/'task18/source-school.private.json')
        assert source['pipeline'] == 'cpac' and source['strategy'] == 'filt_noglobal'
        work = {'dev': [r for r in dev['asd'] if 'CC200' in index[r['key']]['atlases']],
                'ext': ext['asd-cc']}
        assert set(source['rows']) == {r['key'] for r in dev['asd']}
        assert [len(v) for v in work.values()] == [718,156]
        matched, max_change = 0, 0.
        qc = {}
        for side, people in work.items():
            atlas = 'CC200'
            upper = np.triu_indices(200,1)
            parts = {}
            failures = Counter()
            root = OUT/f'cc200-{side}'
            root.mkdir(exist_ok=True)
            if not smoke:
                write(STATUS, dict(state='在跑',matched=matched,total=TOTAL,qc=qc))

            def one(row):
                binding = bind_file(row, source['rows'] if side == 'dev' else {})
                _, fc, _ = atlas_fc(row,atlas,index,set(),None)
                return recover(side,row,binding,atlas,fc.numpy()[upper],upper)

            if smoke:
                state, _, delta = one(people[0])
                print(side, state, delta, flush=True)
                assert state == 'match'
                continue
            for offset in range(0,len(people),40):
                batch = people[offset:offset+40]
                with ThreadPoolExecutor(max_workers=6) as pool:
                    for row, (state, file, delta) in zip(batch,pool.map(one,batch),strict=True):
                        if file is None:
                            failures[state] += 1
                        else:
                            parts[row['key']] = {atlas:[file]}
                            matched += 1
                            max_change = max(max_change,delta)
                qc[side] = dict(matches=len(parts),failures=dict(failures))
                write(STATUS,dict(state='在跑',matched=matched,total=TOTAL,qc=qc,max_abs=max_change))
            if len(parts) == len(people):
                write(root/'manifest.private.json',dict(sources=parts,
                     sha256={v[atlas][0]:digest(root/v[atlas][0]) for v in parts.values()}))
        if smoke:
            return
        if matched != TOTAL:
            write(STATUS,dict(state='未补齐可逐边复核的时序',matched=matched,total=TOTAL,qc=qc,max_abs=max_change))
            return
        write(STATUS,dict(state='已通过逐边核对，CPU 读出在跑',matched=matched,total=TOTAL,qc=qc,max_abs=max_change))
        cohorts.cache_clear()
        worker('Tangent')
        complete = (OUT/'scores/Tangent/asd-cc.json').is_file()
        write(STATUS,dict(state='已完成' if complete else '仍缺合规读出',matched=matched,total=TOTAL,qc=qc,max_abs=max_change))


if __name__ == '__main__':
    main('--smoke' in sys.argv)
