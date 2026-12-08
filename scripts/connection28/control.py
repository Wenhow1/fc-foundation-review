"""Independent single changes to the frozen D1024-2L protocol."""
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
import design as d

ARMS=('C28-profile','C28-edge','C28-net','C28-full')
base_graph=d.graph
base_config=d.config


def config(arm):
    assert arm in ARMS
    return dict(base_config('D1024-2L'),architecture=arm,connection_sha=d.s.e.sha(Path(__file__)))


def network_mean(fc,mask,membership):
    eligible=torch.isfinite(fc)
    eligible.fill_diagonal_(False)
    values=torch.where(eligible & ~mask,fc,0)
    den=eligible.to(fc.dtype) @ membership
    return (values @ membership)/torch.where(den>0,den,1)


def graph(cfg,cell,fc,mask,xyz):
    g=base_graph(cfg,cell,fc,mask,xyz)
    arm=cfg['architecture']
    if arm=='C28-full':
        n = len(fc)
        # Preserve baseline visibility exactly, including any invalid observations.
        i, j = g.fine.edge_index
        attrs = fc.new_zeros((n, n, 2))
        attrs[i, j, 0] = g.fine.edge_attr.flatten()
        attrs[i, j, 1] = 1
        src, dst = (~torch.eye(n, dtype=torch.bool, device=fc.device)).nonzero(as_tuple=True)
        g.fine.edge_index = torch.stack((src, dst))
        g.fine.edge_attr = attrs[src, dst]
    elif arm=='C28-edge':
        g.fine.edge_attr=torch.zeros_like(g.fine.edge_attr)
    elif arm=='C28-profile':
        g.fine.profile=g.fine.profile[:,:len(fc)-1].contiguous()
    elif arm=='C28-net':
        membership=torch.cat([d.s.e.membership(cell,key,False) for key in cfg['scales']],dim=1)
        g.fine.x[:,:488]=network_mean(fc,mask,membership)
    return g


class Model(d.Design):
    def __init__(self,cfg):
        super().__init__(cfg)
        if cfg['architecture']=='C28-full':
            for layer in self.encoder.layers:
                old = layer.conv.lin
                with torch.random.fork_rng(devices=[]):
                    proj = nn.Linear(2, old.weight.shape[0], bias=old.bias is not None)
                with torch.no_grad():
                    proj.weight[:, :1].copy_(old.weight)
                    proj.weight[:, 1].zero_()
                    if old.bias is not None:
                        proj.bias.copy_(old.bias)
                layer.conv.lin = proj
        if cfg['architecture']=='C28-profile':
            for atlas,old in list(self.profiles.items()):
                n=old.in_features//2
                with torch.random.fork_rng(devices=[]):
                    layer=nn.Linear(n,old.out_features,bias=False)
                with torch.no_grad():
                    layer.weight.copy_(old.weight[:,:n])
                self.profiles[atlas]=layer


def check(arm):
    fc=torch.tensor([[1.,.6,-.9],[.6,1.,.4],[-.9,.4,1.]])
    mask=torch.zeros_like(fc,dtype=torch.bool)
    mask[0,2]=mask[2,0]=True
    torch.testing.assert_close(network_mean(fc,mask,torch.ones(3,1))[0],torch.tensor([.3]))
    with patch.object(d,'config',config),patch.object(d,'graph',graph),patch.object(d,'Design',Model):
        d.check(arm)
    cfg=config(arm)
    for cell in d.s.e.index('base'):
        n=len(d.s.e.membership(cell,'Yeo7_strict',False))
        fc=torch.rand(n,n);fc=(fc+fc.T)*.5;xyz=torch.rand(n,3);mask=d.s.grid.edge_mask(fc,.5,11)
        ref=base_graph(cfg,cell,fc,mask,xyz).fine
        g=graph(cfg,cell,fc,mask,xyz).fine
        if arm == 'C28-full':
            i, j = g.edge_index
            assert len(i) == n*(n-1) and (i != j).all()
            assert torch.unique(i*n+j).numel() == len(i)
            visible = ~mask[i,j]
            assert torch.equal(g.edge_attr[:,1], visible.to(fc.dtype))
            assert torch.equal(g.edge_attr[:,0], torch.where(visible, fc[i,j], 0))
        else:
            assert torch.equal(g.edge_index,ref.edge_index)
        assert torch.equal(g.x[:,488:],ref.x[:,488:])
        if arm!='C28-net':assert torch.equal(g.x,ref.x)
        if arm=='C28-edge':assert not g.edge_attr.any()
        elif arm!='C28-full':assert torch.equal(g.edge_attr,ref.edge_attr)
        profile=ref.profile[:,:n-1] if arm=='C28-profile' else ref.profile
        assert torch.equal(g.profile,profile)
        if arm=='C28-net':
            clear=torch.zeros_like(mask)
            a=base_graph(cfg,cell,fc,clear,xyz)
            b=graph(cfg,cell,fc,clear,xyz)
            torch.testing.assert_close(a.fine.x,b.fine.x)


if __name__=='__main__':
    arm,mode=sys.argv[1:]
    if mode=='leak':check(arm)
    else:
        with patch.object(d.s,'config',config),patch.object(d.s,'ScreenModel',Model),patch.object(d.s,'graph',graph):
            d.s.run(arm,mode)
