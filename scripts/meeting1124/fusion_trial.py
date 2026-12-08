"""Exploratory frozen-encoder input fusion. Fixed design, no diagnostic labels used."""
from copy import deepcopy
import hashlib
import json
import numpy as np
import torch
from torch import nn
import engine as e
from stable_gps import configure_encoder
from runner import views, spatial, mapping, graph, cross_statistics

torch.manual_seed(11)
torch.set_num_threads(1)
A,B='ABIDE-I/AAL116','ABIDE-I/CC200'
ck=torch.load(e.FC/'runs/task32/S2/epoch_020.pt',map_location='cpu',weights_only=False)
c=ck['config'];assert ck['step']==82260 and c['variant']=='V4' and c['seed']==11
m=e.build_model(c);configure_encoder(m.encoder,qk_norm=True);m.load_state_dict(ck['model']);m.eval()
for par in m.parameters():par.requires_grad_(False)
class Branch(nn.Module):
    def __init__(self,original):
        super().__init__();self.base=original
        self.extra=nn.Linear(1465,384,bias=False);self.alpha=nn.Parameter(torch.zeros(()))
    def forward(self,x):return self.base(x[:,:1478])+self.alpha*self.extra(x[:,1478:])
branch=Branch(m.encoder.input.statistics);m.encoder.input.statistics=branch
mats={cell:[e.membership(cell,s,False).numpy() for s in c['scales']] for cell in (A,B)}
mb=np.concatenate(mats[B],axis=1);O=mapping(A+'|'+B)
def make(own,src,q):
    fa,xyz=own[A];fb=src[B][0];va,sc=spatial(A,q);vb,_=spatial(B,q)
    extra=cross_statistics(len(fa),[(O,fb,vb,mb)],488)
    g=graph(fa,xyz,va,mats[A],extra)
    ix=torch.from_numpy(np.array(np.where(np.triu(sc & np.isfinite(fa),1))))
    return g,ix,torch.from_numpy(fa[tuple(ix)])
assert e.sha(e.DATA/'index.private.json')=='eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6'
sites={r['key']:r['site'] for r in e.read(e.FC/'runs/task30/private/asd.json')}
rows=[x for x in e.read(e.DATA/'index.private.json') if x['dataset']=='ABIDE-I' and len(x['atlases'])==2 and sites['ABIDE-I/'+x['id']] not in ('UM_1','UM_2')]
def select(part,n):
    people=sorted((r for r in rows if r['split']==part),key=lambda r:hashlib.sha256(('pilot11|'+r['id']).encode()).digest())[:n]
    assert len(people)==n
    return [views(r,set()) for r in people]
if __name__=='__main__':
    train=select('train',32);valid=select('validation',16)
    opt=torch.optim.AdamW([branch.alpha,branch.extra.weight],lr=.00025,weight_decay=.01)
    for i,x in enumerate(train):
        g,ix,y=make(x,x,i%4);opt.zero_grad();loss=(m(g,ix)-y).square().mean()
        assert torch.isfinite(loss);loss.backward();opt.step()
    out=[]
    with torch.no_grad():
        alpha=branch.alpha.item()
        for i,x in enumerate(valid):
            person=[]
            for q in range(4):
                g,ix,y=make(x,x,q);branch.alpha.zero_();base=(m(g,ix)-y).square().mean().item()
                branch.alpha.fill_(alpha);own=(m(g,ix)-y).square().mean().item()
                g,ix,y=make(x,valid[(i+1)%len(valid)],q);wrong=(m(g,ix)-y).square().mean().item()
                person.append([base,own,wrong])
            out.append(np.mean(person,axis=0))
    v=np.array(out);assert np.isfinite(v).all()
    print(json.dumps(dict(train=len(train),validation=len(valid),updates=32,quadrants=4,gate=alpha,
        MSE=dict(zip(['target_only','same_person','different_person'],v.mean(0))),
        same_beats_target_people=int(sum(v[:,1]<v[:,0])),same_beats_different_people=int(sum(v[:,1]<v[:,2]))),indent=2))
