import json
import torch
from v2_model import BlockGINE,inputs,legacy
from v2_pretrain_preflight import edge_mask

@torch.no_grad()
def check(model,data):
    from torch_geometric.nn import GINEConv
    from torch import nn
    from copy import deepcopy
    with torch.enable_grad():
        torch.manual_seed(7)
        original=GINEConv(nn.Sequential(nn.Linear(8,8),nn.GELU()),edge_dim=1,aggr='mean')
        blocked=BlockGINE(deepcopy(original))
        idx=torch.randperm(100*100)[:6000];idx=torch.stack([idx//100,idx%100])
        values=torch.randn(6000,1);h=torch.randn(100,8,requires_grad=True)
        compare=[]
        for layer in (original,blocked):
            result=layer(h,idx,values)
            params=dict(layer.named_parameters())
            grads=torch.autograd.grad(result.square().sum(),(h,*[params[k] for k in sorted(params)]))
            compare.append((result,*grads))
        for a,b in zip(*compare):torch.testing.assert_close(a,b,rtol=3e-5,atol=1e-5)
    model.eval();saved=[];seen=0
    for cell in legacy.e.index('base'):
        n=len(legacy.e.membership(cell,'Yeo7_strict',False))
        values=torch.rand(n,n);values=(values+values.T)/2
        m=edge_mask(values,.5,11);xyz=torch.randn(n,3)
        views=[inputs(cell,values.masked_fill(m,k),xyz,m,torch.Generator().manual_seed(200),True) for k in (-.9,.85)]
        x,y=views
        assert torch.equal(x[1],y[1]) and (x[1].diag()==1).all()
        for k in x[2].keys():
            a,b=x[2][k],y[2][k]
            assert torch.equal(a,b) if torch.is_tensor(a) else a==b
        h,h2=[model.encode([v])[0] for v in views]
        assert torch.equal(h,h2)
        if len(saved)<2 and (not saved or saved[0][0][0]!=x[0]):saved.append((x,h))
        seen+=1
    assert len(saved)==2
    batched=model.encode([v for v,h in saved])
    for h,(_,h0) in zip(batched,saved):torch.testing.assert_close(h,h0,rtol=2e-4,atol=2e-5)
    modified=saved[1][0];modified[2].x.add_(3.)
    hnew=model.encode([saved[0][0],modified])[0]
    assert torch.equal(hnew,batched[0])
    print(json.dumps(dict(leak_cells=seen,batch_vs_separate=True,other_graph_perturbation_bitwise=True,gine_forward_and_gradients=True)))
