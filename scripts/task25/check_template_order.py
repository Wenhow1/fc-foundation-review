"""Compare publisher labels and unrounded MNI coordinates with versioned FC row ledgers."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
aal, power = map(Path, sys.argv[1:3])
for path, expected in ((aal,'fc3aa3001131895e74898b1034a915a93d5dbc644167f02110e895c913f3860e'),
                       (power,'c128cf0e5929745ffdd88812fa496ece562d1fcc8d5f5ba390cbc198ab1bf9e0')):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
official = [tuple(line.split()[1:]) for line in aal.read_text().splitlines() if line.strip()]
with (ROOT/'configs/coordinates/ABIDE_AAL116.tsv').open() as f:
    actual = [(r['label'],r['label_key']) for r in csv.DictReader(f,delimiter='\t')]
assert len(actual)==116 and actual==official
with ZipFile(power) as book:
    rows = ET.fromstring(book.read('xl/worksheets/sheet1.xml')).findall('.//{*}row')[2:266]
errors = {}
for dataset in ('ADHD-200','SZ_UCLA','COBRE'):
    local = (ROOT/'configs/coordinates/txt'/f'{dataset}__Power264.txt').read_text().splitlines()
    assert len(rows)==len(local)==264
    offsets = []
    for n,(sheet,line) in enumerate(zip(rows,local),1):
        cells = {re.sub(r'\d+','',c.attrib['r']): c.findtext('{*}v') for c in sheet}
        assert int(cells['A'])==n
        offsets.extend(abs(float(cells[k])-float(v)) for k,v in zip('GHI',line.split()))
    errors[dataset]=max(offsets)
    assert errors[dataset]<=.500001
print(json.dumps(dict(aal_rows=len(actual),power_rows=len(rows),max_axis_mm=errors)))
