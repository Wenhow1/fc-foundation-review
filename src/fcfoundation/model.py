"""Shared variable-size graph reconstruction with PyG GPSConv.
Input statistics use visible edges only. No atlas-specific learned projections.
"""
import torch
from torch import nn
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GPSConv, GINEConv


def edge_mask(a, ratio=0.5, seed=0):
    if not 0 < ratio < 1:
        raise ValueError('ratio must be strictly between zero and one')
    n = a.shape[0]
    valid = torch.isfinite(a) & torch.isfinite(a.T)
    pairs = torch.triu(valid, diagonal=1).nonzero()
    if len(pairs) < 2:
        raise ValueError('at least two valid pairs required')
    generator = torch.Generator(device=a.device).manual_seed(seed)
    k = min(len(pairs)-1, max(1, round(len(pairs)*ratio)))
    selected = pairs[torch.randperm(len(pairs), generator=generator, device=a.device)[:k]]
    m = torch.zeros((n,n), dtype=torch.bool, device=a.device)
    m[selected[:,0], selected[:,1]] = True
    return m | m.T


def build_graph(a, mask):
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 2:
        raise ValueError('square FC with at least two nodes required')
    if mask.shape != a.shape or mask.dtype != torch.bool or not torch.equal(mask, mask.T) or mask.diagonal().any():
        raise ValueError('symmetric off-diagonal boolean mask required')
    finite = torch.isfinite(a)
    if not torch.equal(finite, finite.T):
        raise ValueError('asymmetric validity')
    if not torch.allclose(a[finite], a.T[finite], atol=1e-6, rtol=0):
        raise ValueError('asymmetric FC')
    if a[finite].abs().max() > 1.000001:
        raise ValueError('expected raw Pearson FC')
    if (mask & ~finite).any():
        raise ValueError('missing data cannot be reconstruction targets')
    n = len(a)
    visible = finite & ~mask & ~torch.eye(n, dtype=torch.bool, device=a.device)
    values = torch.where(visible, a, torch.zeros_like(a))
    degree = visible.sum(1).clamp_min(1)
    # Constant, normalized visible degree, signed mean, absolute mean, RMS.
    x = torch.stack([torch.ones(n,device=a.device), visible.sum(1)/(n-1),
                     values.sum(1)/degree, values.abs().sum(1)/degree,
                     (values.square().sum(1)/degree).sqrt()], dim=1)
    edges = visible.nonzero().T.contiguous()
    attrs = values[edges[0], edges[1]].unsqueeze(1)
    # Target FC is deliberately not attached to the encoder's graph object.
    return Data(x=x, edge_index=edges, edge_attr=attrs, num_nodes=n)


class SharedGPS(nn.Module):
    def __init__(self, width=32, layers=2, heads=4):
        super().__init__()
        if width % heads:
            raise ValueError('width must be divisible by heads')
        self.input = nn.Linear(5,width)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            local = GINEConv(nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,width)),edge_dim=1,aggr='mean')
            # No batch-wide normalization: preserve isolation between people.
            self.layers.append(GPSConv(width,local,heads=heads,norm=None,dropout=0.0))
            self.norms.append(nn.LayerNorm(width))
        self.decoder = nn.Sequential(nn.Linear(3*width,width),nn.GELU(),nn.Linear(width,1),nn.Tanh())

    def encode(self, batch):
        h = self.input(batch.x)
        for layer,norm in zip(self.layers,self.norms):
            h = norm(layer(h,batch.edge_index,batch.batch,edge_attr=batch.edge_attr))
        return h

    def decode(self, h, chunk=2048):
        n = len(h)
        pairs = torch.triu_indices(n,n,offset=1,device=h.device)
        out = h.new_zeros((n,n))
        for p in pairs.split(chunk,dim=1):
            u,v = h[p[0]],h[p[1]]
            y = self.decoder(torch.cat([u+v,(u-v).abs(),u*v],dim=-1)).squeeze(-1)
            out[p[0],p[1]] = y
            out[p[1],p[0]] = y
        out.fill_diagonal_(1)
        return out

    def forward(self, graphs):
        if not graphs:
            raise ValueError('empty graph batch')
        batch = Batch.from_data_list(graphs)
        h = self.encode(batch)
        return [self.decode(h[batch.ptr[i]:batch.ptr[i+1]]) for i in range(len(graphs))]


def reconstruction_loss(prediction, target, mask):
    use = torch.triu(mask & torch.isfinite(target), diagonal=1)
    if not use.any():
        raise ValueError('no valid masked targets')
    return (prediction[use]-target[use]).square().mean()


def subject_balanced_loss(view_losses, owners):
    if not view_losses or len(view_losses) != len(owners):
        raise ValueError('loss and ownership mismatch')
    return torch.stack([torch.stack([v for v,o in zip(view_losses,owners) if o==s]).mean()
                        for s in sorted(set(owners))]).mean()
