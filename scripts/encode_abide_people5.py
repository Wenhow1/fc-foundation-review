"""Lock person partitions before extracting an embedding for each available view."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Batch
from cache_stage3 import load_heads
from fcfoundation.data import validate_fc
from fcfoundation.model import SharedGPS, build_graph
from fcfoundation.training import seed_all


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def immutable(path, value):
    content=json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2)
    if path.exists():
        if path.read_text()!=content:
            raise ValueError(f"Frozen file mismatch: {path}")
    else:
        with path.open('x') as handle:
            handle.write(content)


def load_inputs(run, root, config):
    inv=root/'abide_person_inventory_20261111'
    roster=inv/'people.private.csv'
    index=inv/'usable_views.private.csv'
    assert sha(roster)==json.loads((inv/'summary.json').read_text())['people_sha256']
    people=sorted((row for row in csv_rows(roster) if int(row['n'])>0),key=lambda row:int(row['SUB_ID']))
    ids=[row['SUB_ID'] for row in people]
    assert len(set(ids))==len(ids)==1036
    keys={(row['SUB_ID'],a) for row in people for a in config['atlas_priority'] if row[a]=='1'}
    views=csv_rows(index)
    assert all(v['status']=='complete' for v in views)
    assert {(v['SUB_ID'],v['atlas']) for v in views}==keys and len(views)==len(keys)==3853
    labels=np.array([int(row['diagnosis']=='ASD') for row in people])
    assert {r['diagnosis'] for r in people}=={'ASD','对照'}
    folds=np.full(len(ids),-1)
    cv=StratifiedKFold(config['folds'],shuffle=True,random_state=config['subject_split_seed'])
    for k,(train,test) in enumerate(cv.split(ids,labels)):
        assert not set(train)&set(test)
        folds[test]=k
    assert min(folds)==0
    split=[{'id':i,'fold':int(k),'y':int(y),'views':[a for a in config['atlas_priority'] if (i,a) in keys]} for i,k,y in zip(ids,folds,labels)]
    return split,views,{'roster':sha(roster),'view_index':sha(index)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('--shard',type=int)
    args=p.parse_args()
    run=args.run.resolve()
    root=run.parent
    config=json.loads((run/'abide_people5.json').read_text())
    split,views,hashes=load_inputs(run,root,config)
    path=run/'folds.private.json'
    old=json.loads((run/'stage3_fusion.json').read_text())
    base=root/'stage1_scale_20261111/run'
    weights=base/'last.pt'
    assert sha(weights)==old['backbone_sha256']
    if args.shard is None:
        immutable(path,split)
        immutable(run/'freeze.json',hashes|{'split_sha256':sha(path),'config_sha256':sha(run/'abide_people5.json'),'weights':old['backbone_sha256'],'heads':old['readout_sha256']})
        return
    assert split==json.loads(path.read_text())
    freeze=json.loads((run/'freeze.json').read_text())
    assert freeze['split_sha256']==sha(path) and freeze['config_sha256']==sha(run/'abide_people5.json')
    assert freeze['view_index']==hashes['view_index']
    seed_all(11)
    model=SharedGPS(**json.loads((base/'protocol.json').read_text())['config']['model'])
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=False)['model'])
    model.eval().requires_grad_(False)
    heads=load_heads(root/'stage2_pooling_20261111',old)
    people={p['id']:j for j,p in enumerate(split)}
    banks={}
    addresses=[]
    vectors=[]
    with torch.inference_mode():
        for row in views:
            j=people[row['SUB_ID']]
            if j%4!=args.shard:
                continue
            a=config['atlas_priority'].index(row['atlas'])
            n=config['nodes'][a]
            if row['row']:
                if row['path'] not in banks:
                    banks[row['path']]=np.load(row['path'],mmap_mode='r',allow_pickle=False)
                arr=banks[row['path']][int(row['row'])]
            else:
                arr=np.load(row['path'],allow_pickle=False)
            if row['atlas']=='CC200':
                assert 'Fisher z' in row['format'] and arr.shape==(n*(n-1)//2,)
                upper=np.triu_indices(n,1)
                fc=np.eye(n,dtype=np.float32)
                fc[upper]=fc[(upper[1],upper[0])]=np.tanh(arr)
            else:
                assert row['format']=='Pearson r'
                fc=np.array(arr,dtype=np.float32,copy=True)
            validate_fc(fc,n)
            t=torch.from_numpy(fc)
            graph=Batch.from_data_list([build_graph(t,torch.zeros_like(t,dtype=torch.bool))])
            h=model.encode(graph).unsqueeze(0)
            emb=np.stack([heads[seed]([h])[0,0].numpy() for seed in config['seeds']])
            assert np.isfinite(emb).all() and np.allclose(np.linalg.norm(emb,axis=1),1,atol=1e-5)
            addresses.append([j,a])
            vectors.append(emb)
    np.savez(run/f'embeddings_{args.shard}.private.npz',addresses=addresses,vectors=vectors,split_hash=freeze['split_sha256'])
    print(args.shard,len(addresses),flush=True)


if __name__=='__main__':
    main()
