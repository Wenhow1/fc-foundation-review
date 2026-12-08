"""Task 18 source gate. Only fetch official PCP ROI files for frozen ASD development."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import io
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen

import numpy as np

D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0, str(Q))
from external16.protocol import digest, identity, read, write
from frozen_checkpoint import base
from native import f, h, legacy

ATLAS = {'AAL116':'aal', 'CC200':'cc200', 'CC400':'cc400', 'Harvard–Oxford':'ho',
         'Dosenbach160':'dosenbach160', 'EZ':'ez', 'TT':'tt'}
REFERENCE = ('AAL116','CC200')
ROOTS = ('https://s3.amazonaws.com/fcp-indi/', 'https://fcp-indi.s3.amazonaws.com/')
PREFIX = 'data/Projects/ABIDE_Initiative/Outputs/cpac/filt_noglobal/'
MIN_R = .999999
MAX_EDGE = 2e-5


class Unavailable(Exception):
    pass


class FetchFailed(Exception):
    pass


@lru_cache(maxsize=1)
def bound():
    split = Q.parent/'task6/split-design'
    receipt = read(split/'receipt.json')
    assert digest(split/'development.json') == receipt['development_sha'] == f.DEV_SHA
    assert digest(split/'site-tests.json') == receipt['site_tests_sha']
    approved = set(read(split/'development.json')['asd'])
    old = read(Q.parent/'task7-l/asd.private.json')
    b11 = read(Q/'eval/B11/asd.private.json')
    assert len(approved)==len(old['keys'])==757 and approved==set(old['keys'])
    assert old['keys']==b11['keys'] and old['fold']==b11['fold'] and old['y']==b11['y']
    external = read(split/'site-tests.json')['asd']
    held = {identity(r['key']) for r in external}
    assert len(held)==160 and not (held & set(map(identity,approved)))
    source = read(D/'source-school.private.json')
    assert source['development_sha256']==f.DEV_SHA
    assert source['pipeline']=='cpac' and source['strategy']=='filt_noglobal'
    meta = source['rows']
    assert set(meta)==approved
    cached,_=f.approved_rows(base/'development','asd')
    cache={r['dataset']+'/'+r['id']:r for r in cached}
    assert set(cache)==approved
    assert sum('CC200' in r['atlases'] for r in cached)==718
    groups={r['key']:(r.get('group') or r['key']) for r in h.roster(base/'development','asd',False)[1]}
    assert set(groups)==approved and len(set(groups.values()))==len(approved)
    people=[]
    for key,y,k in zip(old['keys'],old['y'],old['fold'],strict=True):
        r=meta[key]
        assert y==r['y'] and k in range(5)
        assert r['site'] not in ('UM_1','YALE') and re.fullmatch(r'[A-Za-z0-9_]+_\d{7}',r['file'])
        assert key.startswith('ABIDE-I/') and key.split('/')[-1]==str(int(r['file'].rsplit('_',1)[1]))
        people.append(dict(r,key=key,fold=k))
    summary=dict(n=757,fold_n=dict(Counter(old['fold'])),external_overlap=0,
                 forbidden_site_n=0,abide_ii_n=0,pipeline='cpac',strategy='filt_noglobal',
                 dev_sha256=f.DEV_SHA,fold_sha256=hashlib.sha256(bytes(old['fold'])).hexdigest(),
                 cache_index_sha=f.INDEX_SHA,source_ledger_sha=source['source_sha256'])
    return people,cache,summary


def raw_path(row,atlas):
    return D/'roi-private'/ATLAS[atlas]/(row['file']+'.1D')


def official_url(root,row,atlas):
    slug='rois_'+ATLAS[atlas]
    return root+PREFIX+slug+'/'+row['file']+'_'+slug+'.1D'


def parser(blob):
    header = blob.splitlines()[0].decode('ascii').strip()
    if not header.startswith('#'):
        raise ValueError('ROI header absent')
    ids=[int(x.lstrip('#')) for x in header.replace('\t',' ').split() if x.strip('#')]
    x=np.loadtxt(io.BytesIO(blob))
    if x.ndim!=2 or len(set(ids))!=len(ids) or len(ids)!=x.shape[1] or not np.isfinite(x).all():
        raise ValueError('invalid ROI time series')
    return x[:,np.argsort(ids)], tuple(sorted(ids))


def get(row,atlas,*,cache_path=None):
    path=raw_path(row,atlas) if cache_path is None else cache_path
    if path.is_file():
        return path.read_bytes()
    path.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(3):
        root=ROOTS[attempt%len(ROOTS)]
        try:
            with urlopen(official_url(root,row,atlas),timeout=48) as response:
                test=urlparse(response.geturl())
                if test.scheme!='https' or not any(response.geturl().startswith(r+PREFIX) for r in ROOTS):
                    raise FetchFailed('unexpected download source')
                payload=response.read(8_000_001)
            if len(payload)>8_000_000:
                raise FetchFailed('ROI text too large')
            parser(payload)
            tmp=path.with_suffix('.partial')
            tmp.write_bytes(payload)
            tmp.replace(path)
            return payload
        except HTTPError as exc:
            if exc.code==404:
                raise Unavailable('official object 404') from None
            if attempt==2:
                raise FetchFailed('HTTP '+str(exc.code)) from None
        except (URLError,TimeoutError,ConnectionError):
            if attempt==2:
                raise FetchFailed('network timeout or connection error') from None
        except ValueError:
            raise FetchFailed('invalid ROI text from official source') from None
        time.sleep(attempt+1)
    raise FetchFailed('incomplete official download')


def check(row,atlas,cache):
    blob=get(row,atlas)
    x,ids=parser(blob)
    if len(ids)!={'AAL116':116,'CC200':200}[atlas] or len(x)!=row['frames'] or (x.std(0)==0).any():
        return dict(state='shape_or_constant',frames=len(x),regions=len(ids))
    if atlas=='AAL116' and row['aal_sha'] and hashlib.sha256(blob).hexdigest()!=row['aal_sha']:
        return dict(state='source_hash_changed',frames=len(x),regions=len(ids))
    s=cache[row['key']]
    names,fc,_=next(iter(legacy.e.w.views(dict(s,atlases=[atlas]),legacy.e.DATA,set())))
    assert names==atlas
    ij=np.triu_indices(len(ids),1)
    old=fc.numpy()[ij].astype('float64')
    new=np.corrcoef(x.T)[ij]
    r=float(np.corrcoef(new,old)[0,1])
    delta=float(np.max(np.abs(new-old)))
    if not np.isfinite([r,delta]).all():
        return dict(state='nonfinite',frames=len(x),regions=len(ids))
    return dict(state='match' if r>=MIN_R and delta<=MAX_EDGE else 'edge_mismatch',
                frames=len(x),regions=len(ids),r=r,max_abs=delta)


def audit(spot=False):
    people,cache,summary=bound()
    selected=people
    audit_path=D/'provenance.json'
    if spot:
        selected=[next(row for row in people if len(cache[row['key']]['atlases'])==2)]
        audit_path=D/'spot-provenance.json'
    for atlas in REFERENCE:
        allowed=[row for row in selected if atlas in cache[row['key']]['atlases']]
        persisted=D/'edge-audit-private'/ATLAS[atlas]
        def process(row):
            path=persisted/(row['file']+'.json')
            if path.is_file() and read(path)['state']=='match':
                return read(path)
            try:
                result=check(row,atlas,cache)
            except (Unavailable,FetchFailed) as exc:
                return dict(state=str(exc))
            write(path,result)
            return result
        records=[]
        with ThreadPoolExecutor(8) as pool:
            for i,r in enumerate(pool.map(process,allowed),1):
                records.append(r)
                if not spot and i%25==0:
                    write(D/'progress.json',dict(phase='source_gate',atlas=atlas,done=i,total=len(allowed)))
        matched=[r for r in records if r['state']=='match']
        row=dict(expected=len(allowed),counts=dict(Counter(r['state'] for r in records)),
                 min_r=min((r['r'] for r in matched),default=None),
                 max_abs=max((r['max_abs'] for r in matched),default=None))
        summary.setdefault('atlas',{})[atlas]=row
        write(audit_path,summary)
    summary['passed']=all(v['counts'].get('match',0)==v['expected'] for v in summary['atlas'].values())
    write(audit_path,summary)
    if not summary['passed']:
        write(D/'progress.json',dict(phase='source_gate_blocked',receipt=audit_path.name))
        raise SystemExit(2)


def prepare():
    assert read(D/'provenance.json')['passed'], 'existing FC replay must pass first'
    people,_,_=bound()
    summaries={}
    for atlas in ATLAS:
        status=D/'roi-status-private'/ATLAS[atlas]
        def process(row):
            report=status/(row['file']+'.json')
            if report.is_file() and read(report)['state'] in ('ok','official object 404','constant','frame_mismatch'):
                return read(report)
            try:
                x,cols=parser(get(row,atlas))
                state='frame_mismatch' if len(x)!=row['frames'] else 'constant' if (np.ptp(x,axis=0)==0).any() else 'ok'
                rec=dict(state=state,frames=len(x),n=len(cols),cols=cols)
            except (Unavailable,FetchFailed) as exc:
                rec=dict(state=str(exc))
            write(report,rec)
            return rec
        with ThreadPoolExecutor(8) as pool:
            results=[]
            for i,r in enumerate(pool.map(process,people),1):
                results.append(r)
                if i%25==0:
                    write(D/'progress.json',dict(phase='download_and_qc',atlas=atlas,done=i,total=len(people)))
        hits=[r for r in results if r['state']=='ok']
        labelsets={tuple(r['cols']) for r in hits}
        if len(labelsets)>1:
            write(D/'progress.json',dict(phase='label_schema_blocked',atlas=atlas,schemas=len(labelsets)))
            raise SystemExit(2)
        if any(r['state'] not in ('ok','constant','official object 404','frame_mismatch') for r in results):
            write(D/'progress.json',dict(phase='download_blocked',atlas=atlas,counts=dict(Counter(r['state'] for r in results))))
            raise SystemExit(3)
        summaries[atlas]=dict(n=len(hits),qc=dict(Counter(r['state'] for r in results)),
                              frames=dict(Counter(r['frames'] for r in hits)),
                              regions=len(next(iter(labelsets),())),
                              n_ge_t=sum(r['n']>=r['frames'] for r in hits))
        write(D/'coverage.json',summaries)
    write(D/'progress.json',dict(phase='prepared',atlases=len(summaries)))


if __name__=='__main__':
    os.umask(0o077)
    mode=sys.argv[1]
    if mode=='prepare':
        prepare()
    else:
        audit(mode=='spot')
