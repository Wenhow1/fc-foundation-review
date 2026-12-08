"""Sparsify only the local message-passing edge list, after E2 node preparation."""
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import screen as s


def config(arm):
    assert arm == 'E21'
    return {**s.config('E2'), 'architecture':arm, 'sparse_sha':s.e.sha(Path(__file__))}


def keep_edges(index, weights, n):
    src, dst = index
    scores = weights.new_full((n,n), -torch.inf)
    scores[src,dst] = weights.flatten().abs()
    order = scores.argsort(dim=1,descending=True,stable=True)
    counts = (src.bincount(minlength=n)+9)//10
    selected = torch.zeros_like(scores,dtype=torch.bool)
    selected.scatter_(1,order,torch.arange(n,device=index.device)[None,:]<counts[:,None])
    return selected[src,dst] | selected[dst,src]


def graph(cfg,cell,fc,mask,xyz):
    g=s.graph({**cfg,'architecture':'E2'},cell,fc,mask,xyz)
    keep=keep_edges(g.fine.edge_index,g.fine.edge_attr,len(fc))
    g.fine.edge_index=g.fine.edge_index[:,keep].contiguous()
    g.fine.edge_attr=g.fine.edge_attr[keep]
    return g


@torch.no_grad()
def check():
    torch.manual_seed(11)
    torch.set_num_threads(1)
    cfg=config('E21')
    model=s.ScreenModel(cfg).eval()
    s.configure_encoder(model.encoder,qk_norm=True)
    for cell in s.e.index('base'):
        n=len(s.e.membership(cell,'CAB12',False))
        xyz=torch.randn(n,3)
        # Quantized FC creates ties, visible zero edges and both signs.
        raw=torch.randint(-4,5,(n,n)).float()
        fc=(raw+raw.T)/8
        mask=s.grid.edge_mask(fc,.5,11)
        mask[0,:]=True
        mask[:,0]=True
        mask.fill_diagonal_(False)
        expected=torch.zeros_like(mask)
        for i in range(n):
            neighbours=[j for j in range(n) if i!=j and not mask[i,j]]
            ordered=sorted(neighbours,key=lambda j:(-abs(float(fc[i,j])),j))
            expected[i,ordered[:(len(ordered)+9)//10]]=True
        expected=expected|expected.T
        g=graph(cfg,cell,fc,mask,xyz)
        i,j=g.fine.edge_index
        actual=torch.zeros_like(mask)
        actual[i,j]=True
        assert torch.equal(actual,expected) and torch.equal(g.fine.edge_attr.flatten(),fc[i,j])
        assert torch.equal(g.fine.x,s.graph(s.config('E2'),cell,fc,mask,xyz).fine.x)
        ij=mask.triu(1).nonzero().T[:,:8]
        pred=model(g,ij)
        for value in (-.9,.85):
            f=graph(cfg,cell,fc.masked_fill(mask,value),mask,xyz)
            for key in g.fine.keys():
                x,y=g.fine[key],f.fine[key]
                assert torch.equal(x,y) if torch.is_tensor(x) else x==y
            assert torch.equal(pred,model(f,ij))
    print('E21 passed',len(s.e.index('base')),'cells; parameters',sum(p.numel() for p in model.parameters()))


if __name__=='__main__':
    arm,mode=sys.argv[1:]
    if mode=='leak':
        check()
    else:
        with ExitStack() as stack:
            for obj,key,value in [(s.grid,'ROOT',s.BASE),(s.grid,'config',config),(s.e,'build_model',s.ScreenModel),(s.e,'graph',graph)]:
                stack.enter_context(patch.object(obj,key,value))
            s.grid.run(arm,mode)
