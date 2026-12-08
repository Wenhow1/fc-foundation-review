"""E2 edge ablations using the same GPS layer and node feature path."""
import math
import sys
from contextlib import ExitStack
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from stable_gps import QKNormAttention
import screen as s

EDGES = ContextVar("visible_edges")
ARMS = ("E18", "E19", "E20")


def config(arm):
    assert arm in ARMS
    return {**s.config('E2'), 'architecture': arm, 'edge_sha': s.e.sha(Path(__file__))}


class EdgeAttention(QKNormAttention):
    def forward(self, query, key, value, *, key_padding_mask=None, need_weights=True, average_attn_weights=True):
        assert query is key and key is value and query.size(0) == 1
        _, n, width = query.shape
        q, k, v = [part.reshape(1,n,self.num_heads,self.head_dim).transpose(1,2)
                   for part in F.linear(query,self.in_proj_weight,self.in_proj_bias).chunk(3,-1)]
        q,k = [x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6) for x in (q,k)]
        index,r = EDGES.get()
        bias = self.unknown.expand(n,n,self.num_heads).clone()
        bias[index[0],index[1]] = self.edge_mlp(r)
        bias = bias.permute(2,0,1).unsqueeze(0)
        if key_padding_mask is not None:
            bias = bias.masked_fill(key_padding_mask[:,None,None,:], -torch.inf)
        if need_weights:
            weights = ((q@k.transpose(-1,-2))/math.sqrt(self.head_dim)+bias).softmax(-1)
            out = weights@v
            if average_attn_weights:
                weights = weights.mean(1)
        else:
            out = F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
            weights = None
        return self.out_proj(out.transpose(1,2).reshape(1,n,width)), weights


class BiasModel(s.ScreenModel):
    def forward(self, g, ij):
        token = EDGES.set((g.fine.edge_index,g.fine.edge_attr))
        try:
            return super().forward(g,ij)
        finally:
            EDGES.reset(token)


def configure(encoder, **kwargs):
    s.configure_encoder(encoder, **kwargs)
    if getattr(encoder,'edge_bias_enabled',False):
        for layer in encoder.layers:
            attn = EdgeAttention.from_attention(layer.attn)
            attn.edge_mlp = nn.Sequential(nn.Linear(1,16),nn.ReLU(),nn.Linear(16,8))
            attn.unknown = nn.Parameter(torch.zeros(()))
            layer.attn = attn
    return encoder


def model(cfg):
    arm = cfg['architecture']
    m = (BiasModel if arm=='E19' else s.ScreenModel)({**cfg,'architecture':'E2'})
    m.encoder.edge_bias_enabled = arm=='E19'
    if arm=='E20':
        for layer in m.encoder.layers:
            old = layer.conv.lin
            new = nn.Linear(4,old.out_channels,bias=old.bias is not None)
            with torch.no_grad():
                new.weight[:,:1].copy_(old.weight)
                if old.bias is not None:
                    new.bias.copy_(old.bias)
            layer.conv.lin = new
    return m


@lru_cache(None)
def overlap(cell, scales):
    memberships = torch.cat([s.e.membership(cell,k,False) for k in scales],1)
    normalized = F.normalize(memberships,dim=1)
    return normalized@normalized.T


def graph(cfg,cell,fc,mask,xyz):
    g=s.graph({**cfg,'architecture':'E2'},cell,fc,mask,xyz)
    arm=cfg['architecture']
    r=g.fine.edge_attr
    if arm=='E18':
        g.fine.edge_attr=torch.zeros_like(r)
    elif arm=='E20':
        i,j=g.fine.edge_index
        # Existing E2 coordinates are already stored as MNI millimetres / 100.
        distance=(xyz[i]-xyz[j]).norm(dim=1,keepdim=True)
        sim=overlap(cell,tuple(cfg['scales']))[i,j,None]
        g.fine.edge_attr=torch.cat([r,r.abs(),distance,sim],1)
    return g


@torch.no_grad()
def test(arm):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    cfg=config(arm)
    m=model(cfg).eval()
    configure(m.encoder,qk_norm=True)
    for cell in s.e.index('base'):
        n=len(s.e.membership(cell,'CAB12',False))
        fc=torch.rand(n,n)*2-1
        fc=(fc+fc.T)/2
        xyz=torch.randn(n,3)
        mask=s.grid.edge_mask(fc,.5,11)
        ij=mask.triu(1).nonzero().T[:,:8]
        orig=graph(cfg,cell,fc,mask,xyz)
        edge=orig.fine.edge_attr
        i,j=orig.fine.edge_index
        assert not mask[i,j].any() and not (i==j).any()
        if arm=='E18':assert edge.count_nonzero()==0
        else:torch.testing.assert_close(edge[:,0],fc[i,j])
        if arm=='E20':
            torch.testing.assert_close(edge[:,1],fc[i,j].abs())
            torch.testing.assert_close(edge[:,2],(xyz[i]-xyz[j]).norm(dim=1))
        pred=m(orig,ij)
        for val in (-.9,.85):
            changed=graph(cfg,cell,fc.masked_fill(mask,val),mask,xyz)
            for k in orig.fine.keys():
                a,b=orig.fine[k],changed.fine[k]
                assert torch.equal(a,b) if torch.is_tensor(a) else a==b
            assert torch.equal(pred,m(changed,ij))
    print(arm,len(s.e.index('base')),'cells passed; parameters',sum(p.numel() for p in m.parameters()))


def run(arm,mode):
    if mode=='leak':return test(arm)
    with ExitStack() as stack:
        for obj,key,val in [(s.grid,'ROOT',s.BASE),(s.grid,'config',config),(s.grid,'configure_encoder',configure),
                             (s.e,'build_model',model),(s.e,'graph',graph)]:
            stack.enter_context(patch.object(obj,key,val))
        s.grid.run(arm,mode)


if __name__=='__main__':
    run(*sys.argv[1:])
