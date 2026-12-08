"""Generate exchangeable spatially constrained maps without FC or clinical data."""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def quantile(values,p):
    k=(len(values)-1)*p
    a=int(k)
    return values[a]+(k-a)*(values[min(a+1,len(values)-1)]-values[a])


def distances(indices, dist):
    return sorted(dist[i][j] for k,i in enumerate(indices) for j in indices[:k])


def signature(v):
    if not v: return ()
    return (math.floor(sum(v)/len(v)/10), *(math.floor(quantile(v,p)/20) for p in (.25,.5,.75)))


def walk(start,seed,steps,dist,hems,target):
    rng=random.Random(seed)
    groups={g:[i for i,v in enumerate(start) if v==g] for g in target}
    state=list(start)
    accepted=0
    for _ in range(steps):
        i,j=rng.sample(range(len(state)),2)
        a,b=state[i],state[j]
        if a==b or hems[i]!=hems[j]:continue
        left=[j if ix==i else ix for ix in groups[a]]
        if signature(distances(left,dist))!=target[a]:continue
        right=[i if ix==j else ix for ix in groups[b]]
        if signature(distances(right,dist))!=target[b]:continue
        groups[a],groups[b]=left,right
        state[i],state[j]=b,a
        accepted+=1
    return state,accepted


def generate_job(args):
    hub,real,seed,cfg,d,h,target=args
    state,moves=walk(hub,seed,cfg['steps'],d,h,target)
    # Benchmark distance mismatch from a hemisphere-only permutation.
    rng=random.Random(seed)
    hemi_only=list(real)
    for sign in set(h):
        ids=[i for i,x in enumerate(h) if x==sign]
        for i,v in zip(ids,rng.sample([real[i] for i in ids],len(ids))):hemi_only[i]=v
    stats={}
    assert Counter(zip(state,h))==Counter(zip(real,h))
    for g in target:
        def ds(labels):return distances([i for i,v in enumerate(labels) if v==g],d)
        v,ref,loose=ds(state),ds(real),ds(hemi_only)
        assert signature(v)==target[g]
        if not ref:continue
        def w1(x):return sum(abs(a-b) for a,b in zip(ref,x))/len(x)
        stats[g]=(abs(sum(ref)-sum(v))/len(v),w1(v),w1(loose))
    return seed,state,moves,stats


def run(table,protocol,out):
    cfg=json.loads(protocol.read_text())
    assert hashlib.sha256(table.read_bytes()).hexdigest()==cfg['mapping_sha256_power']
    with table.open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
    members=[r for r in rows if int(r['network'])]
    real=[int(r['network']) for r in members]
    xyz=[tuple(int(r[k]) for k in ('x','y','z')) for r in members]
    h=[(x>0)-(x<0) for x,_,_ in xyz]
    d=[[math.dist(a,b) for b in xyz] for a in xyz]
    target={g:signature(distances([i for i,v in enumerate(real) if v==g],d)) for g in set(real)}
    assert len(real)==79
    hub,hm=walk(real,cfg['hub_seed'],cfg['steps'],d,h,target)
    args=[(hub,real,seed,cfg,d,h,target) for seed in range(cfg['first_permutation_seed'],cfg['first_permutation_seed']+cfg['n_permutations'])]
    maps={};diagnostics=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,state,moves,stats in pool.map(generate_job,args):
            maps[str(seed)]=state
            diagnostics.append({'seed':seed,'accepted':moves,'reassigned':sum(a!=b for a,b in zip(state,real)),'per_network_errors_mm':stats})
    out.mkdir(exist_ok=True,parents=True)
    (out/'spatial_maps.json').write_text(json.dumps({'member_rows':[int(r['row']) for r in members],'maps':maps},separators=(',',':'))+'\n')
    (out/'spatial_qc.json').write_text(json.dumps({'hub_accepted':hm,'unique':len(set(map(tuple,maps.values()))),'per_network_error_order':['absolute_mean','Wasserstein1','hemisphere_only_Wasserstein1'],'draws':diagnostics},separators=(',',':'))+'\n')
    print('Unique maps and median reassigned rows',len(set(map(tuple,maps.values()))),statistics.median(v['reassigned'] for v in diagnostics))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('table',type=Path);p.add_argument('protocol',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.table,a.protocol,a.out)
