import csv
import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

def read(p):
    with open(p) as f:return list(csv.DictReader(f,delimiter='\t'))

out=Path('corpus')
views=read(out/'views.private.tsv')
people=read(out/'people.private.tsv')
pairs={(r['dataset'],r['person_id'],r['atlas']) for r in views}
ids={(d,i) for d,i,a in pairs}
assert len(views)==len(pairs) and ids=={(r['dataset'],r['person_id']) for r in people} and len(ids)==len(people)
for r in read(out/'counts.tsv'):
    subset={(d,i,a) for d,i,a in pairs if r['dataset'] in (d,'TOTAL')}
    assert int(r['any_atlas'])==len({(d,i) for d,i,a in subset})
    for a in r.keys()-{'any_atlas','dataset'}:assert int(r[a])==sum(v==a for d,i,v in subset)
for r in views:
    if r['dataset']=='ABIDE-I':
        assert r['source'] in ('PCP_C-PAC','PCP_C-PAC_restored') and r['atlas'] in ('AAL116','CC200')
for tag,ds,f in [('ABIDE','ABIDE-I','abide_ii_210'),('ADHD','ADHD-200','adhd_200_216')]:
    deny={int(r['participant_id']) for r in read(Path('configs/holdouts')/(f+'.tsv'))}
    assert not {int(i) for d,i in ids if d==ds}&deny
split=json.loads(Path('../stage1_scale_20261111/run/split.private.json').read_text())
for tag in ['validation','test']:
    assert not ({i for _,i in split[tag]} & {i for d,i in ids if d.startswith('HCP-')})
receipt=json.loads((out/'receipt.json').read_text())
for p,h in receipt['sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
hd=sorted((r for r in views if r['dataset']=='ADHD-200'),key=lambda r:r['source'])
with (out/'adhd_acquisition.tsv').open('w') as f:
    w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['site','N','matched_rest1_header','header_frames_min','header_frames_max','TR_seconds_values'])
    for site,g in groupby(hd,lambda r:r['source']):
        rows=list(g);times=[int(r['frames'].split()[0]) for r in rows if r['frames']]
        w.writerow([site.split('; ')[1],len(rows),len(times),min(times) if times else '',max(times) if times else '',
                    '|'.join(sorted({r['TR_s'] for r in rows if r['TR_s']}))])
print('Independent per-person, per-view, forbidden roster, provenance and fingerprint checks passed.')
