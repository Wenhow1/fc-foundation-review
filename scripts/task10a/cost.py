"""One-thread CPU scoring costs for the three proposed fusion operators on two real feature views."""
from pathlib import Path
import torch,time,json
from torch import nn
import numpy as np
from fusion import Head
D=Path(__file__).resolve().parent;A=D.parent/'arch25'
file=next((D.parent/'task7-h/features').glob('*-CC200.npz'))
a=torch.from_numpy(np.load(file)['native']).float()[None];b=torch.from_numpy(np.load(file.with_name(file.name.replace('-CC200','-AAL116')))['native']).float()[None]
def overlap(folder):
    mats=[torch.from_numpy(np.load(folder/('ABIDE-I__'+n+'.npy'))).float() for n in ('CC200','AAL116')]
    return [(w/w.sum(0).clamp_min(1e-10)).T for w in mats],mats[0]/mats[0].sum(1,keepdim=True).clamp_min(1e-10)
torch.set_num_threads(1);torch.manual_seed(11)
m116,_=overlap(A/'task5/a0/whole-AAL116-0');m45,back=overlap(A/'slots116/full45')
class Alternative(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='FA':
            self.mix=nn.Sequential(nn.Linear(2048,16),nn.GELU(),nn.Linear(16,1));self.head=nn.Linear(116*1024,1)
        else:
            self.q=nn.Linear(1024,32,bias=False);self.k=nn.Linear(1024,32,bias=False);self.gate=nn.Parameter(torch.zeros(()));self.head=nn.Linear(200*1024,1)
    def forward(self,a,b,on):
        if self.kind=='FA':
            p,q=m116[0]@a,m116[1]@b;g=self.mix(torch.cat((p,q),-1)).sigmoid()*on[:,None,None];g=g*(m116[1].sum(1)>0)[:,None]
            z=p+(q-p)*g
        else:
            p,q=m45[0]@a,m45[1]@b;logit=(self.q(p)@self.k(q).transpose(-1,-2))/32**.5
            prob=logit.masked_fill(m45[1].sum(1)==0,-torch.inf).softmax(-1)
            z=a+self.gate.tanh()*on[:,None,None]*(back@(prob@q))
        return self.head(z.flatten(1))
w=torch.from_numpy(np.load(A/'task5/a0/whole-AAL116-0/ABIDE-I__CC200.npy')).float()
out={}
for k,mod in [('FA',Alternative('FA')),('FB',Head(w,'FB')),('FC',Alternative('FC'))]:
    times=[]
    for i in range(16):
        mod.zero_grad();start=time.perf_counter();mod(a,b,torch.ones(1)).sum().backward();times.append(time.perf_counter()-start)
    out[k]=dict(parameters=sum(p.numel() for p in mod.parameters()),median_forward_backward_ms=1000*np.median(times[3:]))
(D/'cost.json').write_text(json.dumps(out))
