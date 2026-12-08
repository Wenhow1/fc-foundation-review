"""CPU-only parameter inventory and one training-subject V4 input-fusion wiring check."""
import json
import numpy as np
import torch
from torch import nn
import engine as e
from stable_gps import configure_encoder
from runner import views, spatial, mapping, graph, cross_statistics

torch.set_num_threads(1)
torch.manual_seed(11)
counts=[]
for depth in (1,2):
    for width in (512,768,1024):
        cfg=e.specification('V4',11)
        cfg.update(layers=depth,width=width,statistics_width=3*width//4,coordinate_width=width//4)
        m=e.build_model(cfg)
        configure_encoder(m.encoder,qk_norm=True)
        total=sum(p.numel() for p in m.parameters())
        proj=m.encoder.input.statistics
        assert proj.in_features==1478 and proj.out_features==3*width//4
        counts.append(dict(depth=depth,width=width,V4=total,
            plus_115_visible_r_and_115_indicators=total+230*proj.out_features))
        del m

ck=torch.load(e.FC/'runs/task32/S2/epoch_020.pt',map_location='cpu',weights_only=False)
cfg=ck['config'];assert ck['step']==82260 and cfg['variant']=='V4' and cfg['seed']==11 and cfg['qk_norm']
m=e.build_model(cfg);configure_encoder(m.encoder,qk_norm=True);m.load_state_dict(ck['model']);m.eval()
for p in m.parameters():p.requires_grad_(False)
assert e.sha(e.DATA/'index.private.json')=='eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6'
row=next(x for x in e.read(e.DATA/'index.private.json') if x['split']=='train' and x['dataset']=='ABIDE-I' and len(x['atlases'])==2)
own=views(row,set());a='ABIDE-I/AAL116';b='ABIDE-I/CC200'
fa,xyz=own[a];fb=own[b][0];va,sc=spatial(a,0);vb,_=spatial(b,0)
M=lambda cell:[e.membership(cell,s,False).numpy() for s in cfg['scales']]
def extra(raw):
    return cross_statistics(len(fa),[(mapping(a+'|'+b),raw,vb,np.concatenate(M(b),axis=1))],488)
x=extra(fb);altered=fb.copy();altered[~vb]=123
assert np.array_equal(x,extra(altered)) and np.any(x[:,:488])
ix=torch.from_numpy(np.array(np.where(np.triu(sc & np.isfinite(fa),1))))
base=e.graph(cfg,a,torch.from_numpy(fa),torch.from_numpy(~va & ~np.eye(len(fa),dtype=bool)),torch.from_numpy(xyz))
with torch.no_grad():reference=m(base,ix)
g=graph(fa,xyz,va,M(a),x)
class ExtraBranch(nn.Module):
    def __init__(self,original):
        super().__init__();self.original=original;self.other=nn.Linear(x.shape[1],original.out_features,bias=False)
        self.alpha=nn.Parameter(torch.zeros(()))
    def forward(self,v):
        return self.original(v[:,:1478])+self.alpha*self.other(v[:,1478:])
branch=ExtraBranch(m.encoder.input.statistics);m.encoder.input.statistics=branch
prediction=m(g,ix)
torch.testing.assert_close(prediction,reference,atol=0,rtol=0)
loss=(prediction-torch.from_numpy(fa[tuple(ix)])).square().mean()
loss.backward()
assert torch.isfinite(loss) and torch.isfinite(branch.alpha.grad) and branch.alpha.grad.abs()>0
print(json.dumps(dict(parameters=counts,fusion_check=dict(checkpoint='task32/S2/epoch_020.pt',target=a,source=b,
    training_examples=1,scales=len(cfg['scales']),columns=x.shape[1],hidden_source_change_invariant=True,
    zero_gate_prediction_bit_identical=True,finite_nonzero_gate_gradient=True)),indent=2))
