"""Matched AAL116 pilot on development participants outside the provisional UM holdout."""
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import engine as e
from stable_gps import configure_encoder
from train import seal
from updates import learning_rate
from v2_pretrain_preflight import edge_mask,seed_for
from fcfoundation.training import atomic_checkpoint

ROOT=e.FC/'runs/meeting1124_shallow'
ARMS={'L1':(1,'identity',False),'L2':(2,'identity',False),'L1relu':(1,'relu',False),'L1reluProfile':(1,'relu',True)}
CELL='ABIDE-I/AAL116'

def panel():
    meta=e.FC/'runs/task30/private/asd.json'
    assert e.sha(meta)=='c9e97f4bfb73718fe7709900f1937fa920c221ae391a3f6d6a989e60e407d2cc'
    assert e.sha(e.DATA/'index.private.json')=='eeb9c07d6a249ba80ae6ae465d42589344b34198eadf52162d45c148acd560f6'
    sites={r['key']:r['site'] for r in e.read(meta)}
    rows=[r for r in e.read(e.DATA/'index.private.json') if r['dataset']=='ABIDE-I' and 'AAL116' in r['atlases'] and sites['ABIDE-I/'+r['id']] not in ('UM_1','UM_2')]
    rows.sort(key=lambda r:hashlib.sha256(('shallow11|'+r['id']).encode()).digest())
    def pick(split,limit):
        selected=[r for r in rows if r['split']==split][:limit]
        assert len(selected)==limit
        output=[]
        seen=set()
        for r in selected:
            fc,xyz=next((fc,xyz) for a,fc,xyz in e.w.views(r,e.DATA,seen) if a=='AAL116')
            output.append((r['id'],fc,xyz))
        return output
    return pick('train',256),pick('validation',32)

def model(arm):
    depth,act,profile=ARMS[arm];c=e.specification('V4',11)
    c.update(layers=depth,coordinate_activation=act,cosine=True,qk_norm=True)
    m=e.build_model(c);configure_encoder(m.encoder,qk_norm=True)
    if profile:
        old=m.encoder.input.statistics
        new=nn.Linear(old.in_features+230,old.out_features)
        with torch.no_grad():
            new.weight[:,:old.in_features].copy_(old.weight);new.bias.copy_(old.bias)
            new.weight[:,old.in_features:].zero_()
        m.encoder.input.statistics=new
    return m,c

def inputs(item,c,profile,ep):
    key,fc,xyz=item
    mask=edge_mask(fc,.5,seed_for(11,['ABIDE-I',key],'AAL116','validation' if ep==0 else 'train',ep))
    graph=e.graph(c,CELL,fc,mask,xyz)
    if profile:
        visible=torch.isfinite(fc)&~mask&~torch.eye(len(fc),dtype=torch.bool)
        off=~torch.eye(len(fc),dtype=torch.bool)
        values=torch.where(visible,fc,0)[off].reshape(116,115)
        flag=visible[off].reshape(116,115).float()
        x=graph.fine.x
        graph.fine.x=torch.cat((x[:,:-3],values,flag,x[:,-3:]),1)
    ij=mask.triu(1).nonzero().T
    return graph,ij,fc[tuple(ij)]

def run(arm,mode):
    os.umask(0o077)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    smoke=mode=='smoke';dev='cpu' if smoke else 'cuda'
    if not smoke:
        e.configure();torch.cuda.set_per_process_memory_fraction((int(os.environ['CAP_MIB'])-640)*2**20/torch.cuda.get_device_properties(0).total_memory)
    train,val=panel()
    if smoke:train,val=train[:2],val[:2]
    m,c=model(arm);profile=ARMS[arm][2]
    if smoke and profile:
        item=train[0];g,ij,_=inputs(item,c,True,1)
        changed=item[1].clone();changed[tuple(ij)]=0.875;changed[tuple(ij.flip(0))]=0.875
        alt,ij2,_=inputs((item[0],changed,item[2]),c,True,1)
        assert torch.equal(ij,ij2) and torch.equal(alt.fine.x,g.fine.x) and torch.equal(alt.fine.edge_attr,g.fine.edge_attr)
        with torch.no_grad():assert torch.equal(m(alt,ij),m(g,ij))
    m=m.to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.00025,weight_decay=.01)
    d=ROOT/arm/mode;d.mkdir(parents=True,exist_ok=True);last=d/'last.pt'
    h=[];best=float('inf');N=len(train);epochs=2 if smoke else 20
    binding=[arm,e.sha(Path(__file__)),e.sha(Path(__file__).with_name('gps_capacity_run.py'))]
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);assert ck['binding']==binding
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);h=ck['history'];best=ck['best']
        torch.set_rng_state(ck['rng'])
        if not smoke:torch.cuda.set_rng_state(ck['cuda_rng'])
        assert ck['step']==len(h)*N and opt.state
        seal(d,len(h),h[-1]['best_now'],True)
    mu=torch.stack([fc for _,fc,_ in train]).nanmean(0)
    vset=[inputs(r,c,profile,0) for r in val]
    den=float(np.mean([float((mu[tuple(ij)]-y).square().mean()) for _,ij,y in vset]))
    for ep in range(len(h)+1,epochs+1):
        start=time.monotonic();m.train()
        order=torch.randperm(N,generator=torch.Generator().manual_seed(11+ep)).tolist()
        for pos,i in enumerate(order,1):
            t=(ep-1)*N+pos
            lr=learning_rate(t,.00025,1668,5120,True)
            opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
            g,ij,y=inputs(train[i],c,profile,ep)
            loss=(m(g.to(dev),ij.to(dev))-y.to(dev)).square().mean();assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            if pos%25==0:e.dump(d/'progress.json',dict(epoch=ep,step=t,training_seconds_per_step=(time.monotonic()-start)/pos))
            if mode=='measure' and pos==3:break
        m.eval()
        with torch.no_grad():
            errors=np.array([float((m(copy.deepcopy(g).to(dev),ij.to(dev)).cpu().double()-y.double()).square().mean()) for g,ij,y in vset])
        assert np.isfinite(errors).all()
        if mode=='measure':
            peak=max(e.w.process_mib(),640+torch.cuda.max_memory_reserved()/2**20)
            e.dump(d/'capacity.json',dict(peak_MiB=peak));return
        mse=float(errors.mean());better=mse<best;best=min(best,mse)
        h.append(dict(epoch=ep,MSE=mse,E=100*(1-mse/den),seconds=time.monotonic()-start,best_now=better))
        np.save(d/f'e{ep:02}.private.npy',errors)
        ck=dict(model=m.state_dict(),optimizer=opt.state_dict(),config=c,step=t,binding=binding,history=h,best=best,rng=torch.get_rng_state(),cuda_rng=None if smoke else torch.cuda.get_rng_state())
        atomic_checkpoint(last,ck);seal(d,ep,better,True);e.dump(d/'epochs.json',h)
        if smoke:
            check=torch.load(d/f'epoch_{ep:03}.pt',map_location='cpu',weights_only=False)
            assert check['step']==t and e.read(d/'epochs.json')[-1]['MSE']==mse and (d/'best.pt').is_file()
            if ep==1:return
    e.dump(d/'done.json',dict(arm=arm,epochs=h,parameters=sum(p.numel() for p in m.parameters()),people=[N,len(val)],baseline_MSE=den))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=ARMS);p.add_argument('mode',choices=['smoke','measure','train']);a=p.parse_args();run(a.arm,a.mode)
