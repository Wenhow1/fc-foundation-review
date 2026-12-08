"""B backbone, momentum encoder, identity-filtered negatives. No change to reconstruction input."""
import copy,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from formal_bn import FormalBN

def ident(text):return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'big')>>1

def site_order(keys,sites,seed,batch):
    rng=np.random.RandomState(seed);by={}
    for i in rng.permutation(len(keys)):by.setdefault(sites.get(keys[i],'unknown'),[]).append(i)
    blocks=[];tail=[]
    for values in by.values():
        lim=len(values)//batch*batch
        blocks.extend(values[i:i+batch] for i in range(0,lim,batch));tail.extend(values[lim:])
    rng.shuffle(blocks);rng.shuffle(tail)
    return [i for block in blocks for i in block]+tail

class Identity(FormalBN):
    def __init__(self,constant=False,depth=2,hard_negatives=True):
        super().__init__('full','region')
        self.constant=constant
        self.hard_negatives=hard_negatives
        self.key=FormalBN('full','region')
        if depth==1:
            for encoder in (self,self.key):
                encoder.layers=encoder.layers[:1]
                encoder.norms=encoder.norms[:1]
        self.key.load_state_dict(self.state_dict(),strict=False)
        self.key.requires_grad_(False)
        self.register_buffer('bank',torch.zeros(4096,1024))
        for label in ('person','site','atlas'):
            self.register_buffer('bank_'+label,torch.full((4096,),-1,dtype=torch.long))
        self.register_buffer('cursor',torch.zeros((),dtype=torch.long))
        self.stats=[]
    def objective(self,examples,weight):
        views,edges,targets=zip(*examples);h=self.encode(views)
        recon=torch.stack([self.reconstruct(a,b,c) for a,b,c in zip(h,edges,targets)]).mean()
        vs=list(views)
        people=self.people
        if getattr(self,'other_views',None) is not None:
            vs=self.other_views;people=self.other_people
            if len(people)<2:
                return recon,recon,recon.new_zeros(()),torch.stack([v[2].pool.to(x.device)@x.detach() for v,x in zip(views,h)])

        if self.constant:
            vs=[]
            for atlas,p,g in (self.other_views if getattr(self,'other_views',None) is not None else views):
                g=g.clone();g.x[:,-9:]=1
                assert (g.x[:,-9:]==1).all()
                vs.append((atlas,p,g))
            hq=self.encode(vs[::2])
        else:hq=h[::2] if getattr(self,'other_views',None) is None else self.encode(vs[::2])
        def pool(v,hs):return torch.stack([g[2].pool.to(x.device)@x for g,x in zip(v,hs)])
        q=F.normalize(self.projector(pool(vs[::2],hq)),dim=1)
        with torch.no_grad():
            for name,p in self.key.named_parameters():
                p.lerp_(self.get_parameter(name),.01)
            k=F.normalize(self.key.projector(pool(vs[1::2],self.key.encode(vs[1::2]))),dim=1)
        ids=torch.tensor([ident(s) for s in people],device=q.device)
        site=torch.tensor([ident(self.sites[s]) if s in self.sites else -1 for s in people],device=q.device)
        atlas=torch.tensor([ident(v[0]) for v in vs[1::2]],device=q.device)
        valid=self.bank_person>=0
        neg=torch.cat((k,self.bank[valid].detach()),0)
        owners=torch.cat((ids,self.bank_person[valid]))
        stations=torch.cat((site,self.bank_site[valid]))
        atlases=torch.cat((atlas,self.bank_atlas[valid]))
        logits=q@neg.T/.1
        eligible=owners[None,:]!=ids[:,None]
        hard=eligible & (site[:,None]>=0) & (stations[None,:]==site[:,None]) & (atlas[:,None]==atlases[None,:])
        allowed=torch.where(hard.any(1,keepdim=True),hard,eligible) if self.hard_negatives else eligible
        assert not (allowed & (ids[:,None]==owners[None,:])).any()
        pos=(q*k).sum(1,keepdim=True)/.1
        loss=F.cross_entropy(torch.cat((pos,logits.masked_fill(~allowed,-torch.inf)),1),torch.zeros(len(q),dtype=torch.long,device=q.device))
        with torch.no_grad():
            idx=(torch.arange(len(k),device=q.device)+self.cursor)%len(self.bank)
            self.bank[idx]=k;self.bank_person[idx]=ids;self.bank_site[idx]=site;self.bank_atlas[idx]=atlas
            self.cursor.add_(len(k)).remainder_(len(self.bank))
        param=self.network.weight
        gr,gi=[torch.autograd.grad(z,param,retain_graph=True)[0].norm().item() for z in (recon,loss)]
        self.stats.append([len(q),loss.item(),float(((q@k.T).argmax(1)==torch.arange(len(k),device=q.device)).float().mean()),q.detach().std(0,unbiased=False).mean().item(),gi/max(gr,1e-12),hard.sum(1).float().mean().item()])
        return recon+weight*loss,recon,loss,q.detach()
    def epoch_stats(self):
        if not self.stats:return dict(contrast_pairs=0)
        a=np.array(self.stats);self.stats.clear()
        vals=np.average(a[:,1:],axis=0,weights=a[:,0])
        return dict(zip(('infonce_unweighted','batch_top1','projection_subject_sd','gradient_norm_ratio','hard_negatives_mean'),vals))
