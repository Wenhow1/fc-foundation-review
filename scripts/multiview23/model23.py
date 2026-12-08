"""Visible-only multiscale views. Graphs contain no targets or original dense FC."""
from dataclasses import dataclass
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from gps_capacity_run import make_model
from gps_baseline_v1 import prepare_graph,predict

B_SCALE_SIZES={"M1":(7,17,12,96),"M2":(7,17,12,96),"M5":(7,17,12,100),"M6":(7,17,12)}

@dataclass
class Views:
    fine: Data
    coarse: list
    members: list

    def to(self,device):
        return Views(self.fine.to(device),[g.to(device) if g is not None else None for g in self.coarse],
                     [m.to(device) for m in self.members])
    def cuda(self):return self.to('cuda')

def visible_graph(values,observed,xyz):
    n=len(values)
    counts=observed.sum(1)
    den=counts.clamp_min(1)
    feats=torch.stack((torch.ones_like(den),counts/max(1,n-1),values.sum(1)/den,
                       values.abs().sum(1)/den,(values.square().sum(1)/den).sqrt()),1)
    edges=observed.nonzero().T.contiguous()
    return Data(x=torch.cat([feats,xyz],1),edge_index=edges,edge_attr=values[edges[0],edges[1],None],num_nodes=n)

def divide(num,den):
    return num/torch.where(den>0,den,torch.ones_like(den))

def prepare(fc,mask,xyz,matrices,arm):
    fine=prepare_graph(fc,mask,{'true':xyz},'A2')
    if arm=='C0':return fine
    # Reconstruct dense visible-only quantities from the same edge list as C0.
    src,dst=fine.edge_index
    v=torch.zeros_like(fc);v[src,dst]=1
    x=torch.zeros_like(fc);x[src,dst]=fine.edge_attr.flatten()
    if arm in B_SCALE_SIZES:
        m=torch.cat(matrices,1)
        den=v@m; means=divide(x@m,den)
        missing=torch.stack([t.sum(1)==0 for t in matrices],1)
        fine.x=torch.cat((fine.x[:,:5],means,den,(den==0).to(x.dtype),missing.to(x.dtype),xyz),1)
        return Views(fine,[],[])
    coarse=[];members=[]
    for m in matrices:
        mass=m.sum(0);active=mass>0
        m=m[:,active];members.append(m)
        if not active.any():
            coarse.append(None);continue
        den=m.T@(v@m); num=m.T@(x@m)
        # Symmetrize roundoff, remove self-loops, keep observed zero-valued edges.
        den=(den+den.T)*.5;num=(num+num.T)*.5
        obs=den>0;obs.fill_diagonal_(False)
        vals=divide(num,den);vals.masked_fill_(~obs,0)
        coarse.append(visible_graph(vals,obs,(m.T@xyz)/mass[active,None]))
    return Views(fine,coarse,members)

class Model(nn.Module):
    def __init__(self,config,arm,scale_sizes=None):
        super().__init__()
        if scale_sizes is not None:
            scale_sizes = tuple(scale_sizes)
            if arm not in ('M1', 'M2', 'M3', 'M4') or not scale_sizes or min(scale_sizes) < 1:
                raise ValueError('Custom scales require M1–M4 and positive column counts')
        self.arm=arm
        self.encoder=make_model(config,'A2')
        w=config['width']
        if arm in B_SCALE_SIZES:
            branch=self.encoder.input
            old=branch.statistics
            sizes=scale_sizes or B_SCALE_SIZES[arm]
            total=sum(sizes)
            # Keep the initialized M1 weights of every retained input column,
            # including the three common scales' denominators and missing flags.
            reference=nn.Linear(405,old.out_features)
            expanded=reference
            if scale_sizes is not None:
                expanded = nn.Linear(5 + 3 * total + len(sizes), old.out_features)
            elif arm in ('M5','M6'):
                with torch.random.fork_rng(devices=[]):
                    expanded=nn.Linear(5+3*total+len(sizes),old.out_features)
                with torch.no_grad():
                    for block in range(3):
                        src=5+132*block
                        dst=5+total*block
                        expanded.weight[:,dst:dst+36].copy_(reference.weight[:,src:src+36])
                    expanded.weight[:,5+3*total:].copy_(reference.weight[:,401:401+len(sizes)])
            with torch.no_grad():
                expanded.weight[:,:5].copy_(old.weight)
                expanded.bias.copy_(old.bias)
            branch.statistics=expanded
        elif arm in ('M3','M4'):
            count = len(scale_sizes) if scale_sizes is not None else 4
            self.view=nn.Embedding(count+1,w)
            self.back=nn.ModuleList([nn.Linear(w,w,bias=False) for _ in range(count)])

    def encode_view(self,g,view):
        h=self.encoder.input(g.x)
        if self.arm in ('M3','M4'):h=h+self.view.weight[view]
        batch=g.edge_index.new_zeros(len(h))
        for layer,norm in zip(self.encoder.layers,self.encoder.norms):
            h=norm(layer(h,g.edge_index,batch,edge_attr=g.edge_attr))
        return h

    def forward(self,g,ij):
        if self.arm=='C0':return predict(self.encoder,g,ij)
        # The wider statistics projection consumes the prefix; xyz always occupies the final three columns.
        if self.arm in B_SCALE_SIZES:
            branch=self.encoder.input
            h=torch.cat([branch.statistics(g.fine.x[:,:-3]),branch.position(g.fine.x[:,-3:])],1)
            batch=g.fine.edge_index.new_zeros(len(h))
            for layer,norm in zip(self.encoder.layers,self.encoder.norms):
                h=norm(layer(h,g.fine.edge_index,batch,edge_attr=g.fine.edge_attr))
        else:
            if len(g.coarse) != len(self.back) or len(g.members) != len(self.back):
                raise ValueError('Prepared scale count differs from model specification')
            h=self.encode_view(g.fine,0)
            for index,(graph,m,proj) in enumerate(zip(g.coarse,g.members,self.back),1):
                if graph is not None:h=h+proj(m@self.encode_view(graph,index))
        u,v=h[ij[0]],h[ij[1]]
        return self.encoder.decoder(torch.cat((u+v,(u-v).abs(),u*v),1)).flatten()
