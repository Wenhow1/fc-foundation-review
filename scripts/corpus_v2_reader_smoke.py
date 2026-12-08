"""Exercise the v2 person reader and unchanged A2 encoder without taking optimizer steps."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import time
import os

import numpy as np
import torch
from torch_geometric.data import Batch

from corpus_v2_reader import PersonDataset,SIZES,ledger,sha
from fcfoundation.training import seed_for
from gps_baseline_v1 import configure_gpu,model_for,prepare_graph,predict,atomic_json
from fcfoundation.model import edge_mask


def graph(view,seed=11):
    atlas,array,xyz,valid=view
    fc=torch.from_numpy(array)
    mask=edge_mask(fc,.5,seed)
    coords=torch.from_numpy(xyz.copy())
    coords[~torch.from_numpy(valid)]=0
    g=prepare_graph(fc,mask,{'true':coords},'A2')
    n=len(fc)
    assert g.x.shape==(n,8) and torch.equal(g.x[:,5:],coords)
    assert not mask[tuple(g.edge_index)].any()
    return fc,mask,g


def person_backward(model,views,person_key,epoch,device='cuda'):
    """One person's gradients, equal weight across available atlases. Caller owns the update."""
    for v in views:
        fc,mask,g=graph(v,seed_for(11,person_key,v[0],'train',epoch))
        ij=mask.triu(1).nonzero().T
        prediction=predict(model,g.to(device),ij.to(device))
        loss=(prediction-fc[tuple(ij)].to(device)).square().mean()/len(views)
        loss.backward()


def run():
    ds=PersonDataset('cache')
    info=json.loads(Path('cache/summary.json').read_text())
    assert sha(Path('cache/index.private.json'))==info['cache_index_sha256']
    for row in ds.index:
        assert sha(Path('cache')/row['cache'])==row['sha256']
    by_view=defaultdict(list)
    for i,row in enumerate(ds.index):
        for a in row['atlases']:by_view[row['dataset']+'/'+a].append(i)
    seed=np.random.default_rng(11)
    # Choose a shared card immediately before the smoke test allocates GPU memory.
    # Existing production workers have priority, including workers from other tasks.
    from gps_capacity_queue import CARDS,gpu_state
    while True:
        options=[(free,card) for card in CARDS for free,n,ours in [gpu_state(card)]
                 if free>=2500 and n<6 and ours+1250<=10600]
        if options:break
        time.sleep(10)
    os.environ['CUDA_VISIBLE_DEVICES']=max(options)[1]
    configure_gpu()
    model=model_for('A2').cuda()
    initial=[p.detach().clone() for p in model.parameters()]
    summaries={};chosen_people=set()
    for key,people in sorted(by_view.items()):
        selected=seed.choice(people,2,replace=False)
        chosen_people.update(map(int,selected))
        pair=[];inputs=[]
        elapsed=[];ids=[]
        for i in selected:
            view=next(v for v in ds[int(i)] if v[0]==key.split('/')[1])
            prefix='ABIDE'
            if view[0] in ('BN246','Schaefer416','Schaefer116','Glasser379','Gordon349'):
                prefix={'HCP-YA':'A01','HCP-Aging':'A02'}[ds.index[int(i)]['dataset']]
            expected,_=ledger(str(Path('configs/coordinates')/f'{prefix}_{view[0]}.tsv'))
            np.testing.assert_array_equal(view[2],expected)
            assert view[1].shape==(SIZES[view[0]],)*2
            fc,mask,g=graph(view)
            alt=prepare_graph(fc.masked_fill(mask,-.9),mask,{'true':g.x[:,5:]},'A2')
            assert all(torch.equal(getattr(alt,k),getattr(g,k)) for k in ['x','edge_index','edge_attr'])
            inputs.append(g)
            ids.append(ds.index[int(i)]['cache'])
            for rep in range(3):
                torch.cuda.synchronize();start=time.monotonic();model.zero_grad(set_to_none=True)
                fc,mask,g=graph(view);ij=mask.triu(1).nonzero().T
                pred=predict(model,g.to('cuda'),ij.cuda())
                assert pred.shape==(ij.shape[1],)
                loss=(pred-fc[tuple(ij)].cuda()).square().mean()
                loss.backward();torch.cuda.synchronize()
                if rep:elapsed.append(time.monotonic()-start)
            assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        with torch.no_grad():
            single=[model.encode(Batch.from_data_list([g]).to('cuda')) for g in inputs]
            joint=model.encode(Batch.from_data_list(inputs).to('cuda'))
            torch.testing.assert_close(joint,torch.cat(single),rtol=1e-4,atol=1e-5)
        pair_time=float(np.mean(elapsed));summaries[key]={'tested':2,'people':len(people),'mean_seconds':pair_time}
    group_times=[];loads=[];by_size=defaultdict(list)
    for i in sorted(chosen_people):
        torch.cuda.synchronize();start=time.monotonic()
        views=ds[i];loads.append(time.monotonic()-start)
        model.zero_grad(set_to_none=True)
        person_backward(model,views,(ds.index[i]['dataset'],ds.index[i]['id']),1)
        torch.cuda.synchronize();elapsed=time.monotonic()-start
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        group_times.append(elapsed);by_size[len(views)].append(elapsed)
    assert all(torch.equal(x,p) for x,p in zip(initial,model.parameters()))
    hours=10*(sum(v['people']*v['mean_seconds'] for v in summaries.values())+len(ds)*np.mean(loads))/3600
    atomic_json('cache/smoke.json',{'gpu':torch.cuda.get_device_name(0),'tested_combinations':summaries,
        'sampled_people':len(chosen_people),'full_person_seconds_by_view_count':{k:float(np.mean(v)) for k,v in by_size.items()},
        'mean_person_read_seconds':float(np.mean(loads)),'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,
        'estimate_single_gpu_hours_10_epochs':hours,'cache_hashes_checked':len(ds),'weights_unchanged':True,
        'batch_isolation_checked':True,'hidden_values_isolation_checked':True})


if __name__=='__main__':run()
