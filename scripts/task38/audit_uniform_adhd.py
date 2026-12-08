"""Verify the actual held-out reader against all 48 scan-bound source series on school CPU."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from heldout38 import BANK, SCAN, UNIFORM_INDEX_SHA, e, panels, uniform_index
from train38 import groups, batches

def main():
    project=BANK.parents[1]
    sys.path.insert(0,str(BANK.parent/'code'))
    from prepare_scans import adhd_run
    prov=project/'adhd_provenance_20261118/manifest.private.json'
    assert e.sha(prov)=='4abeb03f37097a6863104fc263c3404b70edb425444c49e1fd445c9511205571'
    assert e.sha(BANK/'scans.json')==SCAN
    scans=e.read(BANK/'scans.json')['people'];uniform=uniform_index()
    meta={'ADHD-200/'+str(row['id']):row for row in e.read(prov) if 'ADHD-200/'+str(row['id']) in uniform}
    affected={key for key in uniform if meta[key]['site']=='OHSU' and 'file' in scans[key]}
    assert len(affected)==78
    training=groups([r for r in e.read(e.DATA/'index.private.json') if r['split']=='train'],scans)
    roster={r['dataset']+'/'+r['id'] for r in training['ADHD-200']}
    sampled=set();power=set()
    for ep in (1,2):
        for batch in batches(training,ep):
            for r,atlases in batch:
                key=r['dataset']+'/'+r['id']
                if key in affected:
                    sampled.add(key)
                    if 'Power264' in atlases:power.add(key)
    val=set();checked=Counter();sites=Counter()
    for panel,ds,key,views in panels():
        if (panel,ds)!=('217','ADHD-200'):continue
        assert key not in roster and key not in val
        val.add(key);r=meta[key];rec=uniform[key]
        sites[r['site']]+=1
        ses,run=[int(x.split('-')[1]) for x in scans[key]['scan'].split('/')[-2:]]
        expected=(r['site'],int(key.split('/')[1]),ses,run)
        for atlas,source in [('Power264','Power'),('AAL116sphere','AAL116'),('CC200sphere','CC200')]:
            files=[Path(p) for p in r['ts'][source] if adhd_run(Path(p))==expected]
            assert len(files)==1 and 'NYU' not in str(files[0]).upper()
            assert e.sha(files[0])==rec['source_sha256'][atlas]
            series=np.load(files[0],allow_pickle=False);x=views[atlas][0].numpy()
            assert series.shape==(len(x),rec['frames'])
            fc=np.corrcoef(series).astype(np.float32)
            fc=np.clip((fc+fc.T)*.5,-1,1);np.fill_diagonal(fc,1)
            np.testing.assert_array_equal(x,fc);checked[atlas]+=1
    assert len(val)==16 and len(roster)==305 and roster.isdisjoint(val)
    assert affected<=val|roster and all(n==16 for n in checked.values())
    print(json.dumps(dict(source_commit='6c18551',uniform_index_sha256=UNIFORM_INDEX_SHA,
        adhd_train=len(roster),ohsu_multi_run=78,affected_training=len(roster&affected),
        affected_sampled_first_two_epochs=len(sampled),affected_power_sampled_first_two_epochs=len(power),
        validation=len(val),affected_validation=len(val&affected),validation_by_site=dict(sites),
        same_run_exactly_replayed=dict(checked)),indent=2))
if __name__=='__main__':main()
