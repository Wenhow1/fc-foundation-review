"""Export only the 757 authorized development bindings directly to the compute host."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path('/data2/project-user/neurostorm_2d/fc_foundation')
INV = ROOT / 'abide_person_inventory_20261111'
DESIGN = ROOT / 'task6/split-design'
DEV_SHA = '4e7d293b74ef560607495973e5e2416a5368bd0621de6ece17936b6f41558e21'


def main():
    payload = (DESIGN/'development.json').read_bytes()
    assert hashlib.sha256(payload).hexdigest() == DEV_SHA
    keys = set(json.loads(payload)['asd'])
    assert len(keys) == 757 and all(k.startswith('ABIDE-I/') for k in keys)
    held = {r['key'] for r in json.loads((DESIGN/'site-tests.json').read_bytes())['asd']}
    assert len(held) == 160 and held.isdisjoint(keys)
    history = INV/'history.csv.gz'
    rows = {}
    with gzip.open(history,'rt',encoding='utf-8-sig') as handle:
        for r in csv.DictReader(handle):
            key='ABIDE-I/'+str(int(r['subject_id']))
            if key not in keys or r['pipeline']!='cpac' or r['strategy']!='filt_noglobal':
                continue
            assert key not in rows and r['site'] not in ('UM_1','YALE')
            assert re.fullmatch(r'[A-Za-z0-9_]+_\d{7}',r['file_id'])
            assert int(r['file_id'].rsplit('_',1)[1])==int(r['subject_id'])
            assert int(r['DX_GROUP']) in (1,2)
            rows[key] = dict(file=r['file_id'],site=r['site'],y=int(r['DX_GROUP']=='1'),
                             frames=int(r['frames']),aal_sha=r['roi_sha256'])
    assert set(rows)==keys
    json.dump(dict(development_sha256=DEV_SHA, source_sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                   pipeline='cpac',strategy='filt_noglobal',rows=rows),sys.stdout,sort_keys=True)


if __name__=='__main__':
    main()
