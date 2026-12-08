"""Export millimetre coordinates in the actual FC row order for each admitted source."""
import argparse
import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from corpus_v2_reader import sha, tsv

REPO=Path(__file__).resolve().parents[1]


def export(cache, dest, receipt):
    cache=cache.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    tables=defaultdict(set)
    for view in tsv(cache/'views.private.tsv'):
        tables[view['dataset'],view['atlas']].add(view['coordinate_table'])
    expected={}
    records={}
    for key,paths in sorted(tables.items()):
        assert len(paths)==1
        source,=paths
        rows=tsv(REPO/source)
        assert [int(r['fc_row']) for r in rows]==list(range(1,len(rows)+1))
        mm=np.array([[float(r[k]) for k in ('x_mm','y_mm','z_mm')] for r in rows])
        assert np.isfinite(mm).all()
        ds,atlas=key
        file=dest/(ds+'__'+atlas+'.txt')
        np.savetxt(file,mm,fmt='%.2f',delimiter='\t')
        readback=np.loadtxt(file,delimiter='\t')
        assert readback.shape==mm.shape
        delta=float(np.max(abs(readback-mm)))
        assert delta<=.00500001
        expected[key]=mm.astype(np.float32)/100
        records[key]=dict(dataset=ds,atlas=atlas,file=file.name,coordinate_table=source,
                          rows=len(rows),views_checked=0,max_rounding_mm=round(delta,9),sha256=sha(file))
    for person in json.loads((cache/'index.private.json').read_text()):
        with zipfile.ZipFile(cache/person['cache']) as archive:
            for atlas in person['atlases']:
                key=person['dataset'],atlas
                with archive.open('xyz_'+atlas+'.npy') as f:
                    xyz=np.lib.format.read_array(f,allow_pickle=False)
                np.testing.assert_array_equal(xyz,expected[key])
                with archive.open('fc_'+atlas+'.npy') as f:
                    assert np.lib.format.read_magic(f)==(1,0)
                    shape,_,_=np.lib.format.read_array_header_1_0(f)
                    assert shape==(len(xyz),len(xyz))
                records[key]['views_checked']+=1
    assert {p.name for p in dest.glob('*.txt')}=={r['file'] for r in records.values()}
    with receipt.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(records.values()))),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(records.values())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('cache','dest','receipt'):p.add_argument(name,type=Path)
    a=p.parse_args()
    export(a.cache,a.dest,a.receipt)
