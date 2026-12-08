"""Task 6 V2 inputs, graph-separated GPS and participant-level paired objective."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import Batch, Data
import screen as legacy

ARMS = ("full","noSim","noNodeMask","sameAtlas","full-4L")
SCALES = legacy.e.SCALES["V4"]

@lru_cache(None)
def geometry(cell):
    weights = [legacy.e.membership(cell, s, False) for s in SCALES]
    path = legacy.BASE/"task5/a0/whole-AAL116-1"/(cell.replace("/", "__")+".npy")
    m = torch.from_numpy(np.load(path, allow_pickle=False))
    assert m.shape == (len(weights[0]),116) and torch.isfinite(m).all() and (m>=0).all()
    assert (m.sum(1)>0).all()
    pooled = (m / m.sum(0).clamp_min(torch.finfo(m.dtype).tiny)).mean(1)
    return torch.cat(weights,1), tuple(w.shape[1] for w in weights), torch.stack([w.sum(1)>0 for w in weights],1), pooled

def inputs(cell,fc,xyz,hidden,generator,drop):
    weights,sizes,node_covered,pool = geometry(cell)
    n=len(fc)
    visible=(~hidden).clone()
    visible.fill_diagonal_(False)
    signal=torch.where(visible,fc,0.)
    ij=visible.nonzero().T.contiguous()
    profile=signal.clone()
    if drop:
        profile.masked_fill_(torch.rand(profile.shape,generator=generator)<.2,0.)
    profile.fill_diagonal_(1.)
    den=visible.float()@weights
    mean=(signal@weights)/torch.where(den>0,den,1.)
    supported=den>0
    if drop:
        retain=torch.rand(mean.shape,generator=generator)>=.2
        mean=mean.masked_fill(~retain,0.)
        supported=supported & retain
    coverage=node_covered & torch.stack([s.any(1) for s in supported.split(sizes,1)],1)
    return (cell.split("/")[1],profile,Data(x=torch.cat((xyz,mean,coverage.float()),1),
            edge_index=ij,edge_attr=signal[tuple(ij)][:,None],pool=pool,num_nodes=n))

class BlockGINE(nn.Module):
    """Same mean GINE messages as the baseline; recompute edge blocks in backward."""
    def __init__(self, original):
        super().__init__()
        if original.aggr != "mean" or isinstance(original.eps,nn.Parameter):
            raise ValueError("Expected the registered mean aggregation and fixed epsilon")
        self.lin=original.lin
        self.nn=original.nn
        self.register_buffer("eps",original.eps.clone())

    def contribution(self,h,idx,r):
        message=F.relu(h[idx[0]]+self.lin(r))
        return h.new_zeros(h.shape).index_add(0,idx[1],message)

    def forward(self,h,edge_index,edge_attr):
        summed=torch.zeros_like(h)
        for idx,r in zip(edge_index.split(4096,1),edge_attr.split(4096,0)):
            part=checkpoint(self.contribution,h,idx,r,use_reentrant=False) if self.training else self.contribution(h,idx,r)
            summed=summed+part
        count=torch.bincount(edge_index[1],minlength=len(h)).clamp_min(1)
        return self.nn((1+self.eps)*h+summed/count[:,None])


class V2(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS: raise ValueError(arm)
        self.arm=arm
        cfg=dict(legacy.config("E2"),width=1024,layers=4 if arm=="full-4L" else 2,heads=8)
        enc=legacy.ScreenModel(cfg).encoder
        legacy.configure_encoder(enc,qk_norm=True)
        self.layers,self.norms,self.decoder=enc.layers,enc.norms,enc.decoder
        for layer in self.layers:
            layer.conv=BlockGINE(layer.conv)
        self.position=nn.Sequential(nn.Linear(3,16),nn.GELU())
        self.network=nn.Linear(497,496)
        sizes={}
        for cell in legacy.e.index('base'):
            atlas=cell.split('/')[1]
            n=len(legacy.e.membership(cell,SCALES[0],False))
            assert sizes.setdefault(atlas,n)==n
        self.profiles=nn.ModuleDict({a:nn.Linear(n,512,bias=False) for a,n in sizes.items()})
        self.projector=nn.Sequential(nn.Linear(1024,1024),nn.LayerNorm(1024),nn.ReLU(),nn.Linear(1024,1024),nn.LayerNorm(1024))
        self.predictor=nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256),nn.ReLU(),nn.Linear(256,1024))

    def encode(self,views):
        device=self.position[0].weight.device
        batch=Batch.from_data_list([v[2] for v in views]).to(device)
        groups=defaultdict(list)
        for i,(a,p,_) in enumerate(views):groups[a].append((i,p))
        pieces=[None]*len(views)
        for a,rows in groups.items():
            stacked=torch.cat([p for i,p in rows]).to(device)
            out=self.profiles[a](stacked).split([len(p) for i,p in rows])
            for (i,_),v in zip(rows,out):pieces[i]=v
        h=torch.cat((self.position(batch.x[:,:3]),self.network(batch.x[:,3:]),torch.cat(pieces)),1)
        for layer,norm in zip(self.layers,self.norms):
            h=norm(layer(h,batch.edge_index,batch.batch,edge_attr=batch.edge_attr))
        return h.split([len(v[1]) for v in views])

    def reconstruct(self,h,ij,target):
        def summed(h,pairs,truth):
            u,v=h[pairs[0]],h[pairs[1]]
            pred=self.decoder(torch.cat((u+v,(u-v).abs(),u*v),1)).flatten()
            return F.mse_loss(pred,truth,reduction='sum')
        chunks=[]
        for pairs,y in zip(ij.split(2048,1),target.split(2048)):
            args=(h,pairs.to(h.device),y.to(h.device))
            chunks.append(checkpoint(summed,*args,use_reentrant=False) if self.training else summed(*args))
        return torch.stack(chunks).sum()/len(target)

    def objective(self,examples,weight):
        views,pairs,targets=zip(*examples)
        hidden=self.encode(views)
        reconstruction=torch.stack([self.reconstruct(h,ij,y) for h,ij,y in zip(hidden,pairs,targets)]).mean()
        z=self.projector(torch.stack([v[2].pool.to(h.device)@h for v,h in zip(views,hidden)]))
        p=self.predictor(z)
        peer=z.reshape(-1,2,1024).flip(1).reshape_as(z).detach()
        sim=-F.cosine_similarity(p,peer,dim=1).mean()
        return reconstruction+weight*sim,reconstruction,sim,F.normalize(z.detach(),dim=1)
