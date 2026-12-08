"""V4/S2 grid. Only training rows, encoder size and training mask are configurable."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import engine as e
import probe
from train import seal
from stable_gps import configure_encoder
from updates import learning_rate
from v2_pretrain_preflight import edge_mask,seed_for
from fcfoundation.training import atomic_checkpoint

ROOT=e.FC/'runs/nov24_grid'
GRID={'G1-25':(512,4,25,.5),'G1-50':(512,4,50,.5),'G2-C0':(256,3,100,.5),
      'G2-C1':(384,4,100,.5),'G2-C2':(384,6,100,.5),'G3':(512,4,100,.25)}
SUBSHA='8a9a8ef226e526ec593cc91228409911e7e8662c58d8eec8f1a6a424871d1cec'


def config(arm):
    width,depth,pct,ratio=GRID[arm]
    c=e.specification('V4',11)
    c.update(width=width,layers=depth,heads=8,lr=.00025,statistics_width=3*width//4,coordinate_width=width//4,
             qk_norm=True,cosine=True,stability_arm='S2',mask_fraction=ratio,train_percent=pct)
    return c


def run(arm,mode):
    smoke=mode=='smoke';measure=mode=='measure';device='cpu' if smoke else 'cuda'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not smoke:
        e.configure()
        torch.cuda.set_per_process_memory_fraction((int(os.environ['CAP_MIB'])-640)*2**20/torch.cuda.get_device_properties(0).total_memory)
    tr,val,cache,tables=e.data()
    c=config(arm)
    assert e.sha(ROOT/'subsets.json')==SUBSHA
    allowed=set(e.read(ROOT/'subsets.json')['subsets'][str(c['train_percent'])]['train_row_ordinals']) if c['train_percent']!=100 else set(range(len(tr)))
    n=len(allowed);total=20*n
    m=e.build_model(c);configure_encoder(m.encoder,qk_norm=True);m=m.to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01)
    d=ROOT/arm/mode;d.mkdir(parents=True,exist_ok=True);last=d/'last.pt'
    binding=[SUBSHA,e.binding(),arm,e.sha(Path(__file__))]
    history=[];best=None;prev=None;seen=set()
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        assert ck['config']==c and ck['binding']==binding
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['torch_rng']);np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
        if not smoke:torch.cuda.set_rng_state(ck['cuda_rng'])
        history=ck['history'];best=ck['best'];prev=history[-1]['last_probe']
        assert ck['step']==len(history)*(2 if smoke else n)
        seal(d,len(history),history[-1]['best_now'],True)
    def graph_for(fc,mk,xyz):
        ix=mk.triu(1).nonzero().T
        return e.graph(c,'HCP-Aging/'+e.SIZES[len(fc)],fc,mk,xyz),ix,fc[tuple(ix)]
    with patch.object(probe,'graph_for',graph_for):panel=probe.fixed_panel(cache,tables,8)
    @torch.inference_mode()
    def monitor(small=False):
        m.eval();errs=[];den=[]
        for person in (panel[:1] if small else panel):
            for g,ix,y,b in (person[:1] if small else person):
                pred=m(copy.deepcopy(g).to(device),ix.to(device)).cpu().double()
                errs.append(float((pred-y.double()).square().mean()));den.append(b)
        m.train();return float(100*(1-np.mean(errs)/np.mean(den)))
    for ep in range(len(history)+1,(2 if smoke else 20)+1):
        started=time.monotonic();m.train()
        order=[i for i in torch.randperm(4113,generator=torch.Generator().manual_seed(11+ep)).tolist() if i in allowed]
        assert len(order)==n
        if smoke or measure:order=[i for i in order if tr[i]['dataset']=='HCP-YA'][:2]
        alarms=[];samples=[]
        with (d/f'steps_{ep:02}.jsonl').open('w') as log:
            for pos,i in enumerate(order,1):
                t=(ep-1)*(len(order) if smoke else n)+pos
                person=tr[i];lr=learning_rate(t,c['lr'],1668,total,True)
                opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
                views=list(e.w.views(person,e.DATA,seen));losses=[]
                for atlas,fc,xyz in views:
                    mk=edge_mask(fc,c['mask_fraction'],seed_for(11,[person['dataset'],person['id']],atlas,'train',ep))
                    ix=mk.triu(1).nonzero().T
                    graph=e.graph(c,person['dataset']+'/'+atlas,fc,mk,xyz).to(device)
                    pred=m(graph,ix.to(device));loss=(pred-fc[tuple(ix)].to(device)).square().mean()
                    assert torch.isfinite(loss);losses.append(float(loss.detach()));(loss/len(views)).backward()
                grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True));opt.step()
                if pos%50==0 or pos==len(order) or pos==1:
                    sample=dict(step=t,loss=np.mean(losses),lr=lr,grad_norm_preclip=grad)
                    samples.append(sample);log.write(json.dumps(sample)+'\n');log.flush()
                if t%256==0:
                    score=monitor()
                    if not np.isfinite(score) or prev is not None and prev-score>5:alarms.append(t)
                    prev=score;log.write(json.dumps(dict(step=t,REST2_8=score))+'\n')
                if pos%100==0 or pos==10:e.dump(d/'pace.json',dict(step=t,seconds=(time.monotonic()-started)*n/pos))
        if measure:
            # Include the full largest five-view backward pass and the 8-person monitor.
            monitor();peak=max(e.w.process_mib(),torch.cuda.max_memory_reserved()/2**20+640)
            e.dump(d/'capacity.json',dict(peak_MiB=float(peak),parameters=sum(p.numel() for p in m.parameters())));return
        if smoke:
            score=monitor(True);assert np.isfinite(score)
            h={'E':[None,score]};v={'all':{'MSE':1-score/100}}
        else:
            h,v=e.evaluate(m,c,ep,d/f'e{ep:02}',cache,tables,val,seen,True)
        better=bool(best is None or v['all']['MSE']<best)
        if better:best=v['all']['MSE']
        history.append(dict(epoch=ep,hcp=h,v21=v,alerts=alarms,last_probe=prev,best_now=better,seconds=time.monotonic()-started))
        state=dict(model=m.state_dict(),optimizer=opt.state_dict(),config=c,step=t,history=history,best=best,binding=binding,
                   torch_rng=torch.get_rng_state(),cuda_rng=None if smoke else torch.cuda.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate())
        atomic_checkpoint(last,state);seal(d,ep,better,True)
        e.dump(d/'epochs.json',dict(history=history))
        e.dump(d/'metadata.json',dict(parameters=sum(p.numel() for p in m.parameters()),people=n,updates=t))
        if smoke:
            test=torch.load(d/f'epoch_{ep:03}.pt',map_location='cpu',weights_only=False)
            assert test['step']==t and test['optimizer']['state'] and (d/'best.pt').exists()
            if ep==1:return  # shell invokes again for a real resume into the next epoch
    e.dump(d/'done.json',dict(epoch=len(history),updates=t if 't' in locals() else n*len(history)))

if __name__=='__main__':run(*sys.argv[1:])
