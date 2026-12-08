"""Verify the fixed 20 development records against the official C-PAC filt_noglobal ROI series."""
import csv,hashlib,json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
idx=root.parent/'coordinate_v2_task17/revision-6ibr87eg'
reference={r['id']:r for r in json.loads((idx/'index.private.json').read_text()) if r['dataset']=='ABIDE-I'}
people=json.loads((root/'recipe20/roster.json').read_text())
clean=set(json.loads((root/'Clean.json').read_text())['people'])
assert len(set(people))==len(people)==20 and all('ABIDE-I/'+p in clean for p in people)
with (root.parent/'sealed1125/code/ABIDE_AAL116.tsv').open() as f:
    labels=[int(r['label_key']) for r in csv.DictReader(f,delimiter='\t')]
edge=np.triu_indices(116,1)
records=[]
for slot,p in enumerate(people):
    raw=root/'pcp_series/cpac/filt_noglobal'/f'{slot}.1D'
    with raw.open() as f: header=[int(s.lstrip('#')) for s in f.readline().split() if s!='#']
    assert len(header)==len(set(header))==116 and set(header)==set(labels)
    ts=np.loadtxt(raw)[:,[header.index(label) for label in labels]]
    r=reference[p];cache=idx/r['cache']
    assert hashlib.sha256(cache.read_bytes()).hexdigest()==r['sha256']
    with np.load(cache) as z: expected=z['fc_AAL116'][edge]
    reconstructed=np.corrcoef(ts.T)[edge]
    delta=reconstructed-expected
    records.append(dict(slot=slot+1,frames=len(ts),edges=len(delta),header_in_registered_order=header==labels,
        r=float(np.corrcoef(reconstructed,expected)[0,1]),mae=float(abs(delta).mean()),max_abs=float(abs(delta).max())))
assert all(np.isfinite(r['r']) and r['edges']==6670 for r in records)
print(json.dumps(records,indent=2,allow_nan=False))
