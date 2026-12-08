"""Audit the signed Clean schedule and supply all native views per person."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

D=Path(__file__).resolve().parent
Q=D.parent
PRIVATE=D/'private'/'allviews20'
AUDIT=PRIVATE/'measure-keys.json'


def examples(data, people, epoch, arm, seed):
    batch,counts=[],[]
    for key in people:
        views=data.views(key)
        assert views and len({atlas for atlas,_,_ in views})==len(views)
        # Keep the baseline's view order and mask seed for overlapping views.
        order=np.random.RandomState(seed(data.seed,key,epoch,'pair')).permutation(len(views))
        batch.extend(data.example(key,views[i],epoch,side,arm) for side,i in enumerate(order))
        counts.append(len(views))
    return batch,counts


def person_mean(losses, counts):
    import torch
    assert len(losses)==sum(counts)
    return torch.stack([group.mean() for group in torch.stack(losses).split(counts)]).mean()


def smoke_keys(data):
    grouped={}
    for key in data.train:
        grouped.setdefault(len(data.rows[key]['atlases']),key)
    assert 1 in grouped and max(grouped)>=3
    return [grouped[1],grouped[min(n for n in grouped if n>=3)]]


def measured_keys(case):
    return json.loads(AUDIT.read_text())[case]


def transform(replace):
    replace("cfg.update(task11=tag,entry_sha=digest(entry_path))",
            "cfg.update(task11=tag,task22=True,view_policy='all-native-person-mean',entry_sha=digest(entry_path))")
    replace("keys=sorted(keys,key=nodes,reverse=True)[:args.batch]",
            "keys=allv_measured_keys(os.environ['ALLV_MEASURE_CASE'])")
    replace("    blocks=None\n", "    if args.mode=='smoke':keys=allv_smoke_keys(data)\n    blocks=None\n")
    replace(
        "            batch=[]\n"
        "            for who in people:\n"
        "                if args.mode=='measure':\n"
        "                    views=sorted(data.views(who),key=lambda v:-len(v[1]))\n"
        "                    batch += [data.example(who,views[0 if args.arm=='sameAtlas' else min(i,len(views)-1)],epoch,i,args.arm) for i in (0,1)]\n"
        "                else:batch.extend(data.pair(who,epoch,args.arm))",
        "            batch,view_counts=allv_examples(data,people,epoch,args.arm,seed)")
    replace("                recon=torch.stack([model.reconstruct(h,ij,t) for h,ij,t in zip(hidden,pairs,targets)]).mean()",
            "                recon=allv_person_mean([model.reconstruct(h,ij,t) for h,ij,t in zip(hidden,pairs,targets)],view_counts)")
    replace("            step+=1\n", "            step+=1\n"
            "            if args.mode=='smoke':\n"
            "                dump(d/f'batch-graphs-{step}.json',dict(people=len(people),graphs=len(batch),views=view_counts))\n")
    replace("seconds_in_epoch=time.monotonic()-start, loss=float(loss.detach()), time=time.time(),",
            "seconds_in_epoch=time.monotonic()-start, loss=float(loss.detach()), time=time.time(), graphs=len(batch),")
    replace("peak=dict(batch=len(people),nodes=", "peak=dict(batch=len(people),graphs=len(batch),views=view_counts,nodes=")


def audit():
    from external16.protocol import write
    from task22.registry import OUT
    from v2_release import GEOMETRY
    from v2_train import Clean, legacy

    data=Clean()
    data.use_double_holdout('Clean',design=True)
    assert len(data.train)==3717 and len(data.validation)==191 and not set(data.train)&set(data.validation)

    @lru_cache(None)
    def size(cell):
        return len(legacy.e.membership(GEOMETRY.get(cell,cell),'Yeo7_strict',False))

    nodes={key:tuple(size(key.split('/')[0]+'/'+a) for a in data.rows[key]['atlases']) for key in data.train}
    histogram=Counter()
    tail=Counter()
    worst={}
    peaks={}
    for epoch in range(1,21):
        shuffled=np.random.RandomState(11+epoch).permutation(len(data.train))
        for b in range(0,len(shuffled),16):
            people=[data.train[i] for i in shuffled[b:b+16]]
            sizes=[n for k in people for n in nodes[k]]
            (histogram if len(people)==16 else tail)[len(sizes)]+=1
            if len(people)!=16:
                continue
            for case,value in [('nodes',sum(sizes)),('padded',len(sizes)*max(sizes)**2)]:
                if case not in peaks or value>peaks[case]:
                    peaks[case]=value
                    worst[case]=dict(people=people,graphs=len(sizes),nodes=sum(sizes),max_nodes=max(sizes),
                                     epoch=epoch,step=233*(epoch-1)+b//16+1)
    assert sum(histogram.values())==20*232 and sum(tail.values())==20
    PRIVATE.mkdir(parents=True,exist_ok=True)
    write(AUDIT,{case:w['people'] for case,w in worst.items()})
    write(OUT/'allviews20-sampling.json',dict(
        roster_sha256=hashlib.sha256('\n'.join(data.train).encode()).hexdigest(),
        validation_overlap=0,people=3717,view_counts=dict(Counter(map(len,nodes.values()))),
        full_batch_graphs=histogram,tail_batch_graphs=tail,
        candidates={case:{k:v for k,v in w.items() if k!='people'} for case,w in worst.items()}))


if __name__=='__main__':
    sys.path.insert(0,str(Q))
    audit()
