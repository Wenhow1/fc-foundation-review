"""Independently check the published split, source-specific routing and persisted FCs."""
import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from corpus_v2_reader import PersonDataset, load_view, sha, tsv

ROOT = Path(__file__).resolve().parents[1]


def verify(cache):
    cache = cache.resolve()
    proof = json.loads((cache/'verification.json').read_text())
    rows = tsv(cache/'views.private.tsv')
    assert sha(cache/'views.private.tsv')==proof['manifest_sha256']
    assert sha(cache/'index.private.json')==proof['index_sha256']
    keys = {(r['dataset'], r['person_id'], r['atlas']) for r in rows}
    assert len(keys)==len(rows)
    assert {r['cache_format'] for r in rows}=={'Pearson r'}
    people = {}
    for r in rows:
        k = (r['dataset'], r['person_id'])
        assert people.setdefault(k,r['split'])==r['split']
    pairs = Counter((r['dataset'],r['atlas']) for r in rows)
    counts = tsv(cache/'counts.tsv')
    for r in counts:
        if r['group']=='dataset_atlas' and r['split']=='all':
            assert pairs[tuple(r['name'].split('/'))]==int(r['people'])==int(r['views'])
    per_split = {}
    for split in ('train','validation'):
        ds = PersonDataset(cache, split=split)
        assert {(r['dataset'],r['id']) for r in ds.index}=={k for k,s in people.items() if s==split}
        for r in ds.index:
            assert all((r['dataset'],r['id'],a) in keys for a in r['atlases'])
        per_split[split]=len(ds)
    yale = {a:{(r['person_id'],r['split']) for r in rows if r['dataset']=='YaleNeuroConnect' and r['atlas']==a}
            for a in ('Shen268','Shen368')}
    if all(yale.values()):
        assert yale['Shen268']==yale['Shen368']
    # Regression check for the differing masks using the same synthetic r matrix.
    # This exercises the ABIDE-I branch without reading additional participant data.
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'toy.npy'
        np.save(path,np.eye(264,dtype=np.float32))
        for ds,table,expected in [('ADHD-200','ADHD_Power264.tsv',True),('ABIDE-I','ABIDE_Power264.tsv',False)]:
            row=dict(dataset=ds,atlas='Power264',source='synthetic',path=path,locator='',format='Pearson r',coordinate_table=table)
            _,xyz,mask=load_view(row,ROOT/'configs/coordinates')
            assert (mask[[4,9]]==expected).all()
            if expected:
                np.testing.assert_allclose(xyz[[4,9]],[[.08,.41,-.24],[.52,-.34,-.27]],atol=1e-7,rtol=0)
    return dict(people=len(people),views=len(rows),partitions=per_split,
                yale_people_paired_across_atlases=len(yale['Shen268'] & yale['Shen368']),
                ADHD_rows_5_10_enabled=True,ABIDE_I_Power_rows_5_10_masked=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    print(json.dumps(verify(parser.parse_args().cache),indent=2))
