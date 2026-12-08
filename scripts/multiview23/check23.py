"""Exercise the exact baseline worker and candidate worker on the first 50 people. CPU is selectable."""
import json
import os
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import torch
import numpy as np
import worker
from torch_geometric.data import Data
from runtime23 import Model,prepare,INDEX,get_matrices,update,config,DATA

def parity(people,device):
    c=config('C0')
    ref=worker.make_model(c,'A2').to(device)
    new=Model(c,'C0').to(device)
    opts=[torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01) for m in (ref,new)]
    seen=set()
    order=torch.randperm(len(people),generator=torch.Generator().manual_seed(12)).tolist()
    for i,idx in enumerate(order[:50],1):
        row=people[idx];items=list(worker.views(row,DATA,seen))
        a=worker.update(ref,opts[0],row,items,1,i,c['lr'])
        b=update(new,opts[1],row,items,1,i,c['lr'])
        assert a==b and a['event'] is None
        for p,q in zip(ref.parameters(),new.encoder.parameters()):
            assert torch.equal(p,q)
            for k,s in opts[0].state[p].items():assert torch.equal(s,opts[1].state[q][k])
    if device=='cuda':
        archived=json.loads((worker.RUN/'C0'/'steps_01.jsonl').read_text().splitlines()[0]);assert archived['step']==50
        for field in ('loss','grad_norm_preclip','lr','event'):assert a[field]==archived[field]
    return 50

def same_graph(a,b):
    assert a.num_nodes==b.num_nodes and set(a.keys())==set(b.keys())
    for key in ('x','edge_attr','edge_index'):assert torch.equal(a[key],b[key])

@torch.no_grad()
def readback(people,device):
    seen=set();done={};c=config('C0')
    models={arm:Model(c,arm).eval().to(device) for arm in ('M1','M2','M3','M4')}
    for row in people:
        if not any(row['dataset']+'/'+a not in done for a in list(row['atlases'])+(['AAL116sphere'] if 'additional' in row else [])):continue
        for a,fc,xyz in worker.views(row,DATA,seen):
            key=row['dataset']+'/'+a
            if key in done:continue
            if 'file' not in INDEX[key]:
                done[key]={'passed':False,'reason':INDEX[key]['status']};continue
            mk=worker.mask(row,a,fc,1);other=fc.clone();other[mk]=-fc[mk]+0.0
            assert not torch.equal(other,fc)
            ij=mk.triu(1).nonzero().T
            for arm,model in models.items():
                mat=get_matrices(key,arm in ('M2','M4'))
                assert all(len(m)==len(xyz)==len(fc) for m in mat) and xyz.shape==(len(fc),3)
                g,h=[prepare(x,mk,xyz,mat,arm) for x in (fc,other)]
                same_graph(g.fine,h.fine)
                for coarse,clone in zip(g.coarse,h.coarse):
                    if coarse is None:assert clone is None
                    else:same_graph(coarse,clone)
                if arm in ('M1','M2'):
                    z=g.fine.x
                    assert z.shape==(len(fc),408)
                    assert torch.equal(z[:,269:401].bool(),z[:,137:269]==0)
                    assert torch.equal(z[:,401:405].bool(),torch.stack([m.sum(1)==0 for m in mat],1))
                for x,y in zip(g.members,h.members):assert torch.equal(x,y)
                y1,y2=[model(x.to(device),ij.to(device)) for x in (g,h)]
                assert torch.isfinite(y1).all() and torch.equal(y1,y2)
            done[key]={'passed':True,'nodes':len(fc),'arms':4}
    assert set(done)==set(INDEX)
    return done

def main():
    data=worker.read(DATA/'index.private.json')
    people=[r for r in data if r['split']=='train'];assert len(people)==4113
    device=os.environ.get('FC_TEST_DEVICE','cpu')
    with ExitStack() as stack:
        if device=='cpu':
            # Adapt the original hard-coded transfer for a same-device CPU comparison; math code is unchanged.
            stack.enter_context(patch.object(torch.Tensor,'cuda',lambda t,*a,**k:t))
            stack.enter_context(patch.object(Data,'cuda',lambda g,*a,**k:g))
            from model23 import Views
            stack.enter_context(patch.object(Views,'cuda',lambda g:g))
        directory=Path(os.environ['FC_MV_CHECK']);directory.mkdir(exist_ok=True)
        mode=os.environ.get('FC_CHECK_MODE','all')
        if mode!='parity':
            result=readback(people,device)
            worker.atomic_json(directory/('readback_'+device+'.json'),result)
        if mode=='readback':return
        if device=='cuda':
            worker.configure_gpu()
            if 'FC_MV_TEST_MIB' in os.environ:
                limit=int(os.environ['FC_MV_TEST_MIB'])*2**20
                torch.cuda.set_per_process_memory_fraction(limit/torch.cuda.get_device_properties(0).total_memory)
        n=parity(people,device)
        worker.atomic_json(directory/('parity_'+device+'.json'),dict(device=device,steps=n,model_equal=True,optimizer_equal=True,loss_grad_lr_equal=True))
if __name__=='__main__':main()
