"""Full-corpus task-33 variants. One graph per atlas; all profile values are visible."""
import os
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import engine as e
import train_grid as grid
from model23 import Model, Views, prepare
from gps_baseline_v1 import prepare_graph
from stable_gps import configure_encoder

BASE=e.FC/'runs/arch25'
ARMS=tuple(f'E{i}' for i in range(1,11))
SPLIT={'E8','E9'}
PROFILE={'E6','E7',*SPLIT}

def config(arm):
    assert arm in ARMS
    c=e.specification('V4',11)
    width=1024 if arm=='E9' else 512
    c.update(architecture=arm,implementation_sha=e.sha(Path(__file__)),width=width,layers=1 if arm=='E1' else 2,
             statistics_width=3*width//4,coordinate_width=width//4,
             coordinate_activation={'E3':'relu','E4':'sigmoid','E5':'sin'}.get(arm,'identity'),
             stability_arm='S2',cosine=True,qk_norm=True,train_percent=100)
    if arm=='E10':
        c.update(scales=['Schaefer100','TianS1','Schaefer200','TianS4'],scale_sizes=[116,254],statistics_dim=1117)
    if arm=='E7':
        c.update(scales=[],scale_sizes=[],statistics_dim=5)
    return c

def graph(c,cell,fc,mask,xyz):
    arm=c['architecture']
    matrices=[e.membership(cell,s,False) for s in c['scales']]
    if arm=='E10':
        matrices=[torch.cat(matrices[:2],1),torch.cat(matrices[2:],1)]
    g=prepare(fc,mask,xyz,matrices,'M1') if matrices else Views(prepare_graph(fc,mask,{'true':xyz},'A2'),[],[])
    if arm in PROFILE:
        i,j=g.fine.edge_index
        vals=torch.zeros_like(fc);flags=torch.zeros_like(fc)
        vals[i,j]=g.fine.edge_attr.flatten();flags[i,j]=1
        keep=~torch.eye(len(fc),dtype=torch.bool)
        g.fine.profile=torch.cat([x[keep].reshape(len(fc),-1) for x in (vals,flags)],1)
        g.fine.atlas=cell.split('/')[1]
    return g

class ScreenModel(Model):
    def __init__(self,c):
        arm=c['architecture'];super().__init__(c,'M1',c['scale_sizes'] or [1])
        self.variant=arm
        if arm=='E7':self.encoder.input.statistics=nn.Linear(5,384)
        if arm in SPLIT:
            sizes=(32,64,416,512) if arm=='E9' else (32,64,160,256)
            self.encoder.input.statistics=nn.Linear(5,sizes[0])
            self.encoder.input.position=nn.Linear(3,sizes[1])
            self.views=nn.Linear(1473,sizes[2])
        if arm in PROFILE:
            dimensions={}
            for cell in e.index('base'):
                atlas=cell.split('/')[1]
                n=len(e.membership(cell,'Yeo7_strict',False))
                assert dimensions.setdefault(atlas,n)==n
            self.profiles=nn.ModuleDict({a:nn.Linear(2*(n-1),sizes[3] if arm in SPLIT else 384,bias=False) for a,n in dimensions.items()})
            if arm not in SPLIT:
                for layer in self.profiles.values():nn.init.zeros_(layer.weight)

    def forward(self,g,ij):
        if self.variant not in PROFILE:return super().forward(g,ij)
        x=g.fine.x;b=self.encoder.input
        p=self.profiles[g.fine.atlas](g.fine.profile)
        if self.variant in SPLIT:
            h=torch.cat([b.statistics(x[:,:5]),torch.sin(b.position(x[:,-3:])),self.views(x[:,5:-3]),p],1)
        else:h=torch.cat([b.statistics(x[:,:-3])+p,b.position(x[:,-3:])],1)
        batch=g.fine.edge_index.new_zeros(len(h))
        for layer,norm in zip(self.encoder.layers,self.encoder.norms):
            h=norm(layer(h,g.fine.edge_index,batch,edge_attr=g.fine.edge_attr))
        u,v=h[ij[0]],h[ij[1]]
        return self.encoder.decoder(torch.cat((u+v,(u-v).abs(),u*v),1)).flatten()

def leakage(arm):
    torch.set_num_threads(1)
    c=config(arm);m=ScreenModel(c).eval()
    configure_encoder(m.encoder,qk_norm=True)
    with torch.inference_mode():
        for cell in e.index('base'):
            n=len(e.membership(cell,'Yeo7_strict',False))
            fc=torch.rand(n,n);fc=(fc+fc.T)*.5
            mask=grid.edge_mask(fc,.5,11);xyz=torch.rand(n,3);ix=mask.triu(1).nonzero().T[:,:5]
            a=graph(c,cell,fc,mask,xyz);b=graph(c,cell,fc.masked_fill(mask,-.875),mask,xyz)
            for key in a.fine.keys():
                x,y=a.fine[key],b.fine[key]
                assert torch.equal(x,y) if torch.is_tensor(x) else x==y
            assert torch.equal(m(a,ix),m(b,ix))

def run(arm,mode):
    if mode=='leak':return leakage(arm)
    # E7 uses the common Views wrapper for validation, even with no memberships.
    def checked_eval(m,c,*args):
        ev={**c,'scales':['wrapper']} if arm=='E7' else c
        with patch.object(e,'graph',lambda _c,*a:graph(c,*a)):return original_eval(m,ev,*args)
    original_eval=e.evaluate
    with patch.object(grid,'ROOT',BASE),patch.object(grid,'config',config),patch.object(e,'build_model',ScreenModel),patch.object(e,'graph',graph),patch.object(e,'evaluate',checked_eval):
        grid.run(arm,mode)

if __name__=='__main__':run(*sys.argv[1:])
