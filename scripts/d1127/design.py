"""Three-branch feature design on the frozen E2 training engine."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn
import screen as s

ARMS = {'D1024-2L': (1024, 2), 'D1024-1L': (1024, 1), 'D512-2L': (512, 2)}
e2_config = s.config
base_graph = s.graph
base_model = s.ScreenModel


def config(arm):
    width, depth = ARMS[arm]
    return dict(e2_config('E2'), architecture=arm, width=width, layers=depth,
                statistics_width=width-16, coordinate_width=16, design_sha=s.e.sha(Path(__file__)))


def graph(cfg, cell, fc, mask, xyz):
    g = base_graph(dict(cfg, architecture='E6'), cell, fc, mask, xyz)
    x = g.fine.x
    assert x.shape[1] == 1481
    g.fine.x = torch.cat((x[:, 5:493], x[:, 1469:1478], x[:, -3:]), 1)
    return g


class Design(base_model):
    def __init__(self, cfg):
        super().__init__(dict(cfg, architecture='E2'))
        width = cfg['width']
        self.encoder.input.position = nn.Linear(3, 16)
        self.encoder.input.statistics = nn.Linear(497, width//2-16)
        sizes = {}
        for cell in s.e.index('base'):
            atlas = cell.split('/')[1]
            n = len(s.e.membership(cell, 'Yeo7_strict', False))
            assert sizes.setdefault(atlas, n) == n
        self.profiles = nn.ModuleDict({a:nn.Linear(2*(n-1), width//2, bias=False) for a,n in sizes.items()})

    def forward(self, g, ij):
        fine, inp = g.fine, self.encoder.input
        h = torch.cat((inp.position(fine.x[:, -3:]), inp.statistics(fine.x[:, :-3]),
                       self.profiles[fine.atlas](fine.profile)), 1)
        batch = fine.edge_index.new_zeros(len(h))
        for layer, norm in zip(self.encoder.layers, self.encoder.norms):
            h = norm(layer(h, fine.edge_index, batch, edge_attr=fine.edge_attr))
        u, v = h[ij[0]], h[ij[1]]
        return self.encoder.decoder(torch.cat((u+v, (u-v).abs(), u*v),1)).flatten()


def check(arm):
    torch.manual_seed(11)
    torch.set_num_threads(1)
    cfg = config(arm)
    model = Design(cfg).eval()
    s.configure_encoder(model.encoder, qk_norm=True)
    groups = {}
    for name, p in model.named_parameters():
        group = ('coordinates' if name.startswith('encoder.input.position') else 'networks' if
                 name.startswith('encoder.input.statistics') else 'profiles' if name.startswith('profiles.')
                 else 'decoder' if name.startswith('encoder.decoder.') else 'gps')
        groups[group] = groups.get(group, 0) + p.numel()
    with torch.inference_mode():
        for cell in s.e.index('base'):
            n = len(s.e.membership(cell,'Yeo7_strict',False))
            fc = torch.rand(n,n); fc=(fc+fc.T)/2
            mask = s.grid.edge_mask(fc,.5,11); xyz=torch.rand(n,3)
            a,b=[graph(cfg,cell,fc.masked_fill(mask,value),mask,xyz) for value in (-.9,.85)]
            for key in a.fine.keys():
                x,y=a.fine[key],b.fine[key]
                assert torch.equal(x,y) if torch.is_tensor(x) else x==y
            ij=mask.triu(1).nonzero().T
            assert torch.equal(model(a,ij),model(b,ij))
    d=s.BASE/arm;d.mkdir(exist_ok=True)
    s.e.dump(d/'checks.json',dict(branches=groups,parameters=sum(groups.values()),cells=len(s.e.index('base'))))


if __name__=='__main__':
    arm,mode=sys.argv[1:]
    if mode=='leak':check(arm)
    else:
        with patch.object(s,'config',config),patch.object(s,'ScreenModel',Design),patch.object(s,'graph',graph):
            s.run(arm,mode)
