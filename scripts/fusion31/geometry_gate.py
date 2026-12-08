"""Staff-owned atlas data only. Abort immediately on the first failing spatial test."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from build import support
from multiscale_views import get_ledgers
from features import masks,transport

ROOT=Path('reports/multiview_v1/radius10')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    tmp=p.with_suffix('.incoming');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def table(p,rows):
    with p.open('w') as f:
        out=csv.DictWriter(f,rows[0].keys(),delimiter='\t',lineterminator='\n');out.writeheader();out.writerows(rows)
def overlap_witness(links,visible,score):
    # Independently enumerate endpoint mappings, without using quadrant ids.
    mapped=(links.astype(np.int32) @ visible.astype(np.int32)) @ links.T.astype(np.int32)
    leaks=np.triu(score & (mapped>0),1)
    if not leaks.any():return None
    i,j=np.argwhere(leaks)[0]
    u,v=np.argwhere(links[i,:,None] & visible & links[j,None,:])[0]
    return dict(target_rows=[int(i+1),int(j+1)],source_rows=[int(u+1),int(v+1)],affected_target_edges=int(leaks.sum()))
def main(base,out):
    out.mkdir(exist_ok=True,parents=True);ref=base/'data/multiscale_20261117'
    volumes=base/'task16_atlas_order_20261118/sources'
    own,=(base/'intake_20261110/extracted/A24').glob('FC_Parameter*/FC_Parameter_Extraction/FC_parameter_extraction/Reslice_detached_AAL')
    geomfile=ref/'geometry.npz'
    assert sha(geomfile)==sha(Path('reports/fusion_linear_preflight/geometry.npz'))
    with np.load(geomfile) as f:geom={k:f[k] for k in f.files}
    ledgers=get_ledgers(geom)
    index=read(ROOT/'fine_scale/matrices/index.json')
    assert set(index)==set(read(ROOT/'matrices/index.json')) and len(index)==26
    stats=[];cells={};cohorts=defaultdict(list);bits={}
    for cell,entry in sorted(index.items()):
        p=ROOT/'fine_scale/matrices'/entry['file']
        assert sha(p)==entry['sha256']
        with np.load(p) as z:fine=z['Schaefer100']
        n=len(fine);touch=np.zeros((n,4),bool)
        for i,(_,points,_,idx) in enumerate(support(cell,geom,ledgers,ref,volumes,own)):
            if not len(points):continue
            q=geom['quadrant'][idx] if idx is not None else 2*(points[:,0]>=0).astype(int)+(points[:,1]>=0)
            touch[i,np.unique(q)]=True
        assert i+1==n
        bits[cell]=touch.astype(int).tolist()
        cells[cell]=(fine,touch)
        ds=cell.split('/')[0];cohorts[ds].append(cell)
        tri=np.triu_indices(n,1)
        for q in range(4):
            vis,score=masks(touch,q)
            if ds.startswith('HCP-'):
                c='A01' if ds=='HCP-YA' else 'A02'
                np.testing.assert_array_equal(vis[tri],geom[f'visible_{c}_{n}_{q}'])
                np.testing.assert_array_equal(score[tri],geom[f'score_{c}_{n}_{q}'])
            stats.append(dict(cell=cell,quadrant=q,edges=len(tri[0]),scored=int(score[tri].sum()),visible=int(vis[tri].sum()),
                scored_fraction=float(score[tri].mean()),visible_fraction=float(vis[tri].mean()),hidden_input_fraction=float(1-vis[tri].mean())))
    table(out/'geometry.tsv',stats)
    write(out/'support.json',bits)
    # Freeze actual masks before inspecting transport witnesses or participants.
    write(out/'freeze.json',dict(geometry=sha(geomfile),support_sha256=sha(out/'support.json'),
        fine_index_sha256=sha(ROOT/'fine_scale/matrices/index.json'),mask='native four quadrant union of block pairs, untouched / wholly inside / boundary'))
    for ds,views in cohorts.items():
        for a,b in itertools.permutations(views,2):
            ma,sa=cells[a];mb,sb=cells[b]
            o=transport(ma,mb)
            for q in range(4):
                vb,_=masks(sb,q);_,sc=masks(sa,q)
                witness=overlap_witness(o>0,vb,sc)
                if witness:
                    write(out/'status.json',dict(state='stopped',failed_gate=1,target=a,source=b,quadrant=q,
                        **witness,endpoint_weights=[float(o[i-1,j-1]) for i,j in zip(witness['target_rows'],witness['source_rows'])],
                        scored_edges=int(np.triu(sc,1).sum()),activity='atlas geometry only; no subject files opened'))
                    return 1
    write(out/'status.json',dict(state='geometry_pass',passed=[1]))
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();raise SystemExit(main(a.base,a.out))
