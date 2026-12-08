"""Sequential, fixed-400-update SimSiam diagnostics; no sealed data."""
import argparse
import fcntl
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v2_model import V2, legacy
from v2_train import Clean, ROOT, atomic_link, digest, dump, validate

@lru_cache(None)
def regions(cell):
    path = legacy.BASE/'task5/a0/whole-AAL116-1'/(cell.replace('/', '__')+'.npy')
    matrix = torch.from_numpy(np.load(path))
    mass = matrix.sum(0)
    return (matrix / mass.clamp_min(torch.finfo(matrix.dtype).tiny)).T, mass > 0

class Contrast(V2):
    def __init__(self, method, arm="full"):
        super().__init__(arm)
        self.regional = method != 'bn'
        self.penalty = method == 'vicreg'
        self.projector = nn.Sequential(nn.Linear(1024,1024,bias=False),nn.BatchNorm1d(1024),nn.ReLU(),
                                       nn.Linear(1024,1024,bias=False),nn.BatchNorm1d(1024,affine=False))
        self.predictor = nn.Sequential(nn.Linear(1024,256,bias=False),nn.BatchNorm1d(256),nn.ReLU(),nn.Linear(256,1024))

    def pooled(self, views, hidden, datasets):
        if not self.regional:
            h = torch.stack([v[2].pool.to(x.device) @ x for v,x in zip(views,hidden)])[:,None,:]
            return h,torch.ones(h.shape[:2],device=h.device,dtype=torch.bool)
        values, masks = [], []
        for view, x, ds in zip(views,hidden,datasets):
            w,m = regions(ds+'/'+view[0])
            values.append(w.to(x.device) @ x)
            masks.append(m.to(x.device))
        return torch.stack(values),torch.stack(masks)

    def apply_heads(self, x, valid):
        # One BN forward per side, omitting empty slots. Pair order is preserved.
        rows = x[valid]
        pre = self.projector[:-1](rows)
        z = self.projector[-1](pre)
        p = self.predictor(z)
        def scatter(v):
            canvas = x.new_zeros(x.shape)
            return canvas.masked_scatter(valid[:,:,None].expand_as(canvas),v.flatten())
        return scatter(z),scatter(p),scatter(pre)

    def loss(self, examples, datasets):
        views, pairs, y = zip(*examples)
        h = self.encode(views)
        rec = torch.stack([self.reconstruct(x,ij,t) for x,ij,t in zip(h,pairs,y)]).mean()
        inputs,valid = self.pooled(views,h,datasets)
        za,pa,a = self.apply_heads(inputs[::2],valid[::2])
        zb,pb,b = self.apply_heads(inputs[1::2],valid[1::2])
        shared = valid[::2] & valid[1::2]
        assert shared.any(1).all()
        sim = -.5*(F.cosine_similarity(pa,zb.detach(),dim=-1)+F.cosine_similarity(pb,za.detach(),dim=-1))
        sim = ((sim*shared).sum(1)/shared.sum(1)).mean()
        penalty = rec.new_zeros(())
        if self.penalty:
            # Between-person variance at fixed regions before output BN.
            for values,mask in [(a,valid[::2]),(b,valid[1::2])]:
                count=mask.sum(0)
                mu=values.sum(0)/count.clamp_min(1)[:,None]
                var=((values-mu).square()*mask[:,:,None]).sum(0)/(count-1).clamp_min(1)[:,None]
                penalty += .5*F.relu(1-torch.sqrt(var[count>=2]+1.e-4)).mean()
        return rec+.1*sim+penalty,rec,sim,penalty

@torch.no_grad()
def probe(model, data, people):
    model.eval(); views=[];datasets=[]
    for k in people:
        v={item[0]:item for item in data.views(k)}
        for atlas in ('AAL116','CC200'):
            g,_,_=data.example(k,v[atlas],0,0,'full',True)
            views.append(g);datasets.append('ABIDE-I')
    hidden=[model.encode([g])[0] for g in views]
    x,valid=model.pooled(views,hidden,datasets)
    active=valid.all(0)
    assert active.any()
    # Use identical regions for every query and candidate. Center each atlas
    # separately at each region over the fixed people before computing cosine.
    v=model.projector(x[:,active].reshape(-1,1024)).reshape(len(x),-1,1024)
    a,b=v[::2],v[1::2]
    sd=.5*(F.normalize(a,dim=-1).std(0,unbiased=False).mean()+F.normalize(b,dim=-1).std(0,unbiased=False).mean())
    a=F.normalize(a-a.mean(0),dim=-1); b=F.normalize(b-b.mean(0),dim=-1)
    cross=(torch.einsum('ikd,jkd->ij',a,b)/a.shape[1]).cpu().numpy()
    n=len(people);ix=np.arange(n); f=cross.argmax(1);r=cross.argmax(0)
    acc=lambda perm: .5*(np.mean(f==perm)+np.mean(r[perm]==ix))
    observed=acc(ix)
    rng=np.random.RandomState(2130)
    p=(1+sum(acc(rng.permutation(n))>=observed for _ in range(2000)))/2001
    own=float(cross.diagonal().mean());other=float(cross[~np.eye(n,dtype=bool)].mean())
    return dict(z_std=sd.item(),centered_same=own,centered_other=other,gap=own-other,
                top1=float(observed),forward=float(np.mean(f==ix)),reverse=float(np.mean(r==ix)),permutation_p=p,n=n)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=['bn','region','vicreg'])
    parser.add_argument('mode',choices=['smoke','measure','run'])
    parser.add_argument('--through',type=int,default=2)
    args=parser.parse_args()
    smoke=args.mode=='smoke'
    device='cpu' if smoke else 'cuda'
    batch=2 if smoke else 16
    torch.set_num_threads(2);torch.manual_seed(11)
    if not smoke:
        budget=int(os.environ['V2_GPU_BUDGET_MIB'])
        torch.cuda.set_per_process_memory_fraction((budget-1024)*2**20/torch.cuda.get_device_properties(0).total_memory)
    model=Contrast(args.method).to(device)
    data=Clean()
    candidates=sorted(k for k in data.validation if k.startswith('ABIDE-I/') and {'AAL116','CC200'}.issubset(data.rows[k]['atlases']))
    fixed=np.random.RandomState(121).choice(candidates,12,replace=False).tolist()
    val=np.random.RandomState(121).choice(data.validation,8,replace=False).tolist()
    dest=(Path('/dev/shm/task6-anticollapse') if smoke else ROOT/'anticollapse')/args.method/args.mode
    dest.mkdir(parents=True,exist_ok=True)
    lock=(dest/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lr_peak=.00025*batch
    opt=torch.optim.AdamW(model.parameters(),lr=lr_peak,weight_decay=.01)
    last=dest/'last.pt';history=[];raw=[];start=0
    bind=dict(method=args.method,source=digest(Path(__file__)),model=digest(ROOT/'v2_model.py'),clean_sha=digest(ROOT/'private/Clean.json'),batch=batch,lr_peak=lr_peak)
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);assert ck['bind']==bind
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);history,raw,start=ck['history'],ck['raw'],ck['step']
        torch.set_rng_state(ck['rng'])
        if not smoke:torch.cuda.set_rng_state(ck['cuda_rng'])
        del ck
    limit=args.through if smoke else (1 if args.mode=='measure' else 400)
    keys=data.train
    if smoke:keys=[k for k in keys if k.startswith('ABIDE-I/')][:2]
    if args.mode=='measure':
        keys=sorted(keys,key=lambda k:-sum(sorted([len(legacy.e.membership(data.rows[k]['dataset']+'/'+a,'Yeo7_strict',False)) for a in data.rows[k]['atlases']],reverse=True)[:2]))[:16]
    per_epoch=len(keys)//batch
    if not history and args.mode!='measure':history=[dict(step=0,**probe(model,data,fixed),val_reconstruction=validate(model,data,val if not smoke else val[:1]))]
    then=time.monotonic()
    for step in range(start+1,limit+1):
        epoch=(step-1)//per_epoch+1;off=(step-1)%per_epoch*batch
        select=np.random.RandomState(11+epoch).permutation(len(keys))[off:off+batch]
        examples=[];datasets=[]
        for i in select:
            k=keys[i];datasets.extend([k.split('/')[0]]*2)
            if args.mode=='measure':
                vv=sorted(data.views(k),key=lambda v:-len(v[1]))
                examples.extend([data.example(k,vv[min(j,len(vv)-1)],epoch,j,'full') for j in (0,1)])
            else:examples.extend(data.pair(k,epoch,'full'))
        model.train();opt.zero_grad(set_to_none=True)
        warm=math.ceil(len(keys)/batch)
        scale=step/warm if step<=warm else .5*(1+math.cos(math.pi*(step-warm)/(19*warm)))
        lr=lr_peak*scale;opt.param_groups[0]['lr']=lr
        loss,rec,sim,var=model.loss(examples,datasets)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
        raw.append(dict(step=step,reconstruction=rec.item(),similarity=sim.item(),variance_penalty=var.item(),lr=lr))
        if args.mode=='measure':
            dump(dest/'peak.json',dict(batch=batch,views=len(examples),reserved_MiB=torch.cuda.max_memory_reserved()/2**20,seconds=time.monotonic()-then));return
        if step==1:dump(dest/'status.json',raw[-1])
        if smoke or step%50==0:
            window=raw[-1:] if smoke else raw[-50:]
            score=validate(model,data,val if not smoke else val[:1])
            row=dict(step=step,epoch=epoch,lr=lr,elapsed=time.monotonic()-then,
                     **{k:float(np.mean([x[k] for x in window])) for k in ('reconstruction','similarity','variance_penalty')},
                     val_reconstruction=score,**probe(model,data,fixed))
            history.append(row)
            tmp=last.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),step=step,bind=bind,history=history,raw=raw,
                            rng=torch.get_rng_state(),cuda_rng=None if smoke else torch.cuda.get_rng_state()),tmp)
            tmp.replace(last)
            if smoke:atomic_link(last,dest/f'epoch_{epoch:03}.pt')
            if score<=min(r['val_reconstruction'] for r in history[1:]):atomic_link(last,dest/'best.pt')
            dump(dest/'status.json',row);dump(dest/'history.json',history)
            print(json.dumps(row),flush=True)
    if limit==(2 if smoke else 400):
        # Report evidence for review. For fallback only, require significance and
        # that fixed-set spread has not halved or declined throughout the last 200 steps.
        tail=[r['z_std'] for r in history[-4:]]
        allow=history[-1]['permutation_p']<.05 and tail[-1]>=.5*history[0]['z_std'] and not all(a>b for a,b in zip(tail,tail[1:]))
        dump(dest/'done.json',dict(step=limit,passes_diagnostic=allow,bind=bind))
if __name__=='__main__': main()
