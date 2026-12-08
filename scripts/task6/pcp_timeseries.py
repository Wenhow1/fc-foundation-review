"""Test official PCP time series for the 20 registered development participants."""
import csv
import hashlib
import io
import itertools
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError

import numpy as np

os.umask(0o077)
root = Path('/data2/project-user/neurostorm_2d/fc_foundation/task6')
work = root/'pcp_series'
work.mkdir(exist_ok=True)
roster=json.loads((root/'recipe20/roster.json').read_text())
assert len(roster)==20
orders = [json.loads((root/'recipe20_match'/f'{i}.json').read_text()) for i in range(20)]
if all(x['assigned_r']>.9 for x in orders):
    raise SystemExit('Row-order check explains the discrepancy; review the common permutation first.')
index=root.parent/'coordinate_v2_task17/revision-6ibr87eg'
records={r['id']:r for r in json.loads((index/'index.private.json').read_text()) if r['dataset']=='ABIDE-I'}
meta=Path('/data/data_repo/FC_dataset/ABIDE/meta/Phenotypic_V1_0b_preprocessed1.csv')
with meta.open(encoding='utf-8-sig') as f:
    names={int(r['SUB_ID']):r['FILE_ID'] for r in csv.DictReader(f)}
labels=list(csv.DictReader((root.parent/'sealed1125/code/ABIDE_AAL116.tsv').open(),delimiter='\t'))
keys=[int(r['label_key']) for r in labels]
tri=np.triu_indices(116,1)
def score(args):
    pipeline,strategy,i=args
    out=work/pipeline/strategy
    out.mkdir(parents=True,exist_ok=True)
    key=names[int(roster[i])]
    txt=out/f'{i}.1D'
    if not txt.exists():
        url=f'https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/{pipeline}/{strategy}/rois_aal/{key}_rois_aal.1D'
        for retry in range(3):
            try:
                with urllib.request.urlopen(url,timeout=12) as response:
                    data=response.read(10_000_000)
                break
            except HTTPError as error:
                if error.code in (403,404):return dict(pipeline=pipeline,strategy=strategy,slot=i+1,status=f'HTTP {error.code}')
                if retry==2:return dict(pipeline=pipeline,strategy=strategy,slot=i+1,status=f'HTTP {error.code}')
            except OSError as error:
                if retry==2:return dict(pipeline=pipeline,strategy=strategy,slot=i+1,status=type(error).__name__)
            time.sleep(1+retry)
        tmp=txt.with_suffix('.part');tmp.write_bytes(data);tmp.replace(txt)
    data=txt.read_bytes()
    try:
        ts=np.loadtxt(io.BytesIO(data))
        header=[int(s.lstrip('#')) for s in data.splitlines()[0].decode().strip().split() if s!='#']
        if set(header)!=set(keys) or len(header)!=116:
            return dict(pipeline=pipeline,strategy=strategy,slot=i+1,status='label mismatch',n_labels=len(header))
        mat=np.corrcoef(ts[:,[header.index(x) for x in keys]],rowvar=False)[tri]
        row=records[roster[i]]
        cache=index/row['cache']
        assert hashlib.sha256(cache.read_bytes()).hexdigest()==row['sha256']
        with np.load(cache) as z: truth=z['fc_AAL116'][tri]
        good=np.isfinite(mat)&np.isfinite(truth)
        values={}
        for method,v in [('r',mat),('z',np.arctanh(np.clip(mat,-.999999,.999999)))]:
            values[method]=float(np.corrcoef(v[good],truth[good])[0,1])
            values[method+'_mae']=float(abs(v[good]-truth[good]).mean())
        return dict(pipeline=pipeline,strategy=strategy,slot=i+1,status='ok',frames=len(ts),valid=int(good.sum()),**values)
    except (ValueError,IndexError) as err:
        return dict(pipeline=pipeline,strategy=strategy,slot=i+1,status=type(err).__name__)
with ThreadPoolExecutor(6) as pool:
    args=itertools.product(('cpac','ccs','dparsf','niak'),('filt_global','filt_noglobal','nofilt_global','nofilt_noglobal'),range(20))
    for r in pool.map(score,args):
        dst=work/r['pipeline']/r['strategy']/f"{r['slot']-1}.json"
        dst.write_text(json.dumps(r,allow_nan=False))
