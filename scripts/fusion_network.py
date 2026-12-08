"""Shared FC encoder, observed-area block pooling, and symmetric target-ROI decoder."""
import torch
from torch import nn
from torch_geometric.data import Batch
from fcfoundation.model import SharedGPS,build_graph


class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=SharedGPS(width=32,layers=2,heads=4)
        self.pair_decoder=self.encoder.decoder
        del self.encoder.decoder
        self.identity=nn.Parameter(torch.empty(112,32))
        nn.init.normal_(self.identity,std=.02)
        self.missing=nn.Parameter(torch.zeros(32))
        self.messages=nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True)
        self.combine=nn.Linear(65,32)

    def encode_view(self,fc,visible,overlap):
        hidden=~visible
        hidden.fill_diagonal_(False)
        g=build_graph(fc.masked_fill(hidden,0),hidden)
        device=self.identity.device
        graph=Batch.from_data_list([g]).to(device)
        h=self.encoder.encode(graph)
        active=graph.x[:,1]>0
        weighted=overlap*active[:,None]
        count=weighted.sum(0)
        pooled=(weighted.T@h)/count.clamp_min(1e-12)[:,None]
        return pooled,count>0

    def recover(self,views,overlap):
        vectors=torch.stack([v for v,_ in views])
        available=torch.stack([flag for _,flag in views])
        count=available.sum(0)
        pooled=(vectors*available[:,:,None]).sum(0)/count.clamp_min(1)[:,None]
        k=len(pooled)
        identity=torch.cat((self.identity[:k-19],self.identity[-19:]))
        blocks=torch.where(count[:,None]>0,pooled,self.missing)+identity
        blocks=self.messages(blocks[None])[0]
        fraction=overlap/overlap.sum(1,keepdim=True).clamp_min(1e-12)
        coverage=fraction@(count>0).to(fraction.dtype)
        return self.combine(torch.cat((fraction@blocks,fraction@identity,coverage[:,None]),dim=1)),coverage

    def decode(self,h,indices):
        i,j=indices
        u,v=h[i],h[j]
        return self.pair_decoder(torch.cat((u+v,(u-v).abs(),u*v),dim=1)).flatten()
