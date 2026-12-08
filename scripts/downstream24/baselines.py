"""Pinned dense models and a PyG port of BrainGNN's ROI-conditioned convolutions."""
from types import SimpleNamespace
import torch
from torch import nn
from torch_geometric.nn import MessagePassing, TopKPooling
from torch_geometric.utils import add_remaining_self_loops, softmax, scatter


class ROIConv(nn.Module):
    def __init__(self,n,width):
        super().__init__()
        self.filters=nn.Sequential(nn.Linear(n,8,bias=False),nn.ReLU(),nn.Linear(8,width*32))
        self.bias=nn.Parameter(torch.empty(32).uniform_(-width**-.5,width**-.5))

    def forward(self,x,edges,w,identity):
        edges,w=add_remaining_self_loops(edges,w,fill_value=1,num_nodes=len(x))
        h=(x[:,None,:]@self.filters(identity).reshape(len(x),x.shape[1],32)).squeeze(1)
        src,dst=edges
        weight=softmax(w,dst,num_nodes=len(x))
        return scatter(h[src]*weight[:,None],dst,dim=0,dim_size=len(x),reduce="mean")+self.bias


class BrainGNN(nn.Module):
    def __init__(self,n,outputs):
        super().__init__()
        self.conv1,self.conv2=ROIConv(n,n),ROIConv(n,32)
        self.pool1,self.pool2=[TopKPooling(32,ratio=.5,nonlinearity=torch.sigmoid) for _ in range(2)]
        self.head=nn.Sequential(nn.Linear(128,32),nn.ReLU(),nn.BatchNorm1d(32),nn.Dropout(.5),
                                nn.Linear(32,512),nn.ReLU(),nn.BatchNorm1d(512),nn.Dropout(.5),nn.Linear(512,outputs))

    def forward(self,x):
        features=[]
        scores1,scores2=[],[]
        for fc in x:
            n=len(fc)
            i,j=torch.triu_indices(n,n,offset=1,device=fc.device)
            keep=fc[i,j].abs().topk(max(1,len(i)//10)).indices
            pairs=torch.stack((i[keep],j[keep]))
            edges=torch.cat((pairs,pairs.flip(0)),1)
            w=fc[edges[0],edges[1]].abs()
            pos=torch.eye(n,device=fc.device)
            h=self.conv1(fc,edges,w,pos)
            h,edges,w,_,perm,s1=self.pool1(h,edges,w)
            first=torch.cat((h.amax(0),h.mean(0)))
            adj=fc.new_zeros((len(h),len(h)))
            adj[edges[0],edges[1]]=w
            adj.fill_diagonal_(1)
            adj=adj@adj
            adj.fill_diagonal_(0)
            edges=adj.nonzero().T
            h=self.conv2(h,edges,adj[edges[0],edges[1]],pos[perm])
            h,_,_,_,_,s2=self.pool2(h,edges,adj[edges[0],edges[1]])
            scores1.append(s1.sigmoid())
            scores2.append(s2.sigmoid())
            features.append(torch.cat((first,h.amax(0),h.mean(0))))
        self.scores=(torch.stack(scores1),torch.stack(scores2))
        return self.head(torch.stack(features))

    def auxiliary(self,labels,regression):
        penalty=0
        for s in self.scores:
            ordered=s.sort(dim=1).values
            k=max(1,s.shape[1]//2)
            penalty-=ordered[:,-k:].clamp_min(1e-10).log().mean()
            penalty-=(1-ordered[:,:k]).clamp_min(1e-10).log().mean()
        if not regression:
            for group in labels.unique():
                s=self.scores[0][labels==group].sigmoid()
                penalty+=(s-s.mean(0)).square().sum(1).mean()
        return .1*penalty


class EdgeToEdge(MessagePassing):
    """PyG edge update: each (i,j) receives row i and column j filter responses."""
    def __init__(self, block, n):
        super().__init__(node_dim=0)
        self.row,self.col=block.cnn1,block.cnn2
        self.n=n
        self.register_buffer("edges",torch.cartesian_prod(torch.arange(n),torch.arange(n)).T.contiguous())

    def edge_update(self,row_j,col_i):
        return row_j+col_i

    def forward(self,x):
        row=self.row(x).squeeze(-1).permute(2,0,1)
        col=self.col(x).squeeze(-2).permute(2,0,1)
        edge=self.edge_updater(self.edges,row=row,col=col)
        return edge.reshape(self.n,self.n,x.shape[0],-1).permute(2,3,0,1).contiguous()


class DenseBaseline(nn.Module):
    def __init__(self,name,n,outputs):
        super().__init__()
        from bnt24.brainnetcnn import BrainNetCNN
        from bnt24.BNT.bnt import BrainNetworkTransformer
        cfg=SimpleNamespace(dataset=SimpleNamespace(node_sz=n))
        if name=="bnt":
            # Native attention uses four heads. Pad the feature dimension using
            # the authors' identity embedding only for non-divisible atlas sizes.
            extra=(-n)%4
            cfg.model=SimpleNamespace(sizes=[n,min(100,n)],pooling=[False,True],orthogonal=True,
                                      freeze_center=True,project_assignment=True,
                                      pos_encoding="identity" if extra else "none",pos_embed_dim=extra)
            self.model=BrainNetworkTransformer(cfg)
            self.model.fc[-1]=nn.Linear(32,outputs)
        else:
            self.model=BrainNetCNN(cfg)
            self.model.e2econv1=EdgeToEdge(self.model.e2econv1,n)
            self.model.e2econv2=EdgeToEdge(self.model.e2econv2,n)
            self.model.dense3=nn.Linear(30,outputs)

    def forward(self,x):
        return self.model(None,x)
