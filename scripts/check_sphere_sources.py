"""Verify source-specific coordinates and compare five people's cached FCs per source."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from corpus_v2_reader import PersonDataset, sha, tsv, load_view
from integrate_coordinate_v2 import COORD, REPO, priority


def verify(cache):
    root=Path('/data/data_repo/FC_dataset/ADHD-200/fmri/raw')
    sources={}
    for atlas in ('AAL116','CC200'):
        table=COORD/f'ADHD_{atlas}sphere.tsv'
        rows=tsv(table)
        src=root/(atlas+'VoxMNI.txt')
        xyz=np.loadtxt(src)
        assert {r['source_sha256'] for r in rows}=={sha(src)}
        np.testing.assert_array_equal(xyz,[[float(r[k+'_mm']) for k in 'xyz'] for r in rows])
        assert all(float(r['radius_voxels'])==2.5 for r in rows)
        sources[atlas+'sphere']=(table,xyz)
    ms=COORD/'MS-A12_AAL116_ruleB.tsv'
    refs=tsv(COORD/'ABIDE_AAL116.tsv')
    rows=tsv(ms)
    assert [int(r['fc_row']) for r in rows if r['fc_row']!=r['reference_row']]==list(range(5,39))
    for r in rows:
        ref=refs[int(r['reference_row'])-1]
        assert all(r[k]==ref[k] for k in ('x_mm','y_mm','z_mm'))
    reader=PersonDataset(cache,split='all')
    ix={(r['dataset'],r['id']):i for i,r in enumerate(reader.index)}
    groups=defaultdict(dict)
    for r in tsv(cache/'views.private.tsv'):
        dataset,atlas=r['dataset'],r['atlas']
        if dataset not in ('ADHD-200','ADNI2','COBRE','SZ_UCLA','MS-A12'):continue
        if atlas in sources:
            assert REPO/r['coordinate_table']==sources[atlas][0]
        if dataset=='MS-A12':
            assert REPO/r['coordinate_table']==ms and atlas=='MS-A12_AAL116'
        groups[dataset,atlas][r['person_id']]=r
    stats=[]
    for (ds,atlas),people in sorted(groups.items()):
        error=0.; multiple=0
        ordered=sorted(people,key=lambda p:priority((ds,p),'sphere readback'))
        if ds=='ADHD-200' and atlas in sources:
            single=[pid for pid in ordered if len(json.loads(people[pid]['locator']))==1]
            repeated=[pid for pid in ordered if len(json.loads(people[pid]['locator']))>1]
            ordered=single[:3]+repeated[:2]
        for pid in ordered[:5]:
            r=people[pid]
            a,xyz,valid=next((a,pos,v) for name,a,pos,v in reader[ix[ds,pid]] if name==atlas)
            reference=np.array([[float(x[k+'_mm']) for k in 'xyz'] for x in tsv(REPO/r['coordinate_table'])],np.float32)/100
            np.testing.assert_array_equal(xyz,reference)
            assert a.shape==(len(xyz),len(xyz)) and np.isfinite(a).all() and np.isfinite(xyz).all()
            if r['source_format']=='ROI timeseries':
                paths=json.loads(r['locator'])
                # Independent calculation: normalize each ROI vector then take its dot products.
                z=[]
                for p in paths:
                    assert 'NYU' not in p.upper() and int(Path(p).name.split('_session_')[0].rsplit('-',1)[1])==int(pid)
                    x=np.asarray(np.load(p,allow_pickle=False),dtype=np.float64)
                    x-=x.mean(1,keepdims=True)
                    x/=np.linalg.norm(x,axis=1,keepdims=True)
                    z.append(x@x.T)
                target=z[0] if len(z)==1 else np.tanh(np.mean(np.arctanh(np.clip(z,-1+1e-15,1-1e-15)),axis=0))
                np.fill_diagonal(target,1)
                multiple+=len(z)>1
            else:
                target,_,_=load_view(dict(r,format=r['source_format'],source='source check'),COORD)
            error=max(error,float(np.max(np.abs(a-target))))
        assert len(ordered)>=5 and error<=1e-6
        stats.append(dict(dataset=ds,atlas=atlas,people=5,nodes=len(xyz),max_fc_abs_error=error,
                          max_xyz_error=0,nonfinite=0,multirun_replays=multiple))
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('cache',type=Path)
    print(json.dumps(verify(parser.parse_args().cache),indent=2))
