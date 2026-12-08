"""Task 22: frozen updates, independent continuation verification, and paired evaluation artifacts."""
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from worker import (DATA, T10, CONTEXT, configure_gpu, coordinates, data_digest, dev_data, ensure, make_model,
                    parameter_counts, process_mib, read, sha, update, views, save_state, atomic_json, atomic_checkpoint, Monitor)
from configs import config
from metrics22 import hcp_eval,internal_eval

ROOT=Path(os.environ['FC_CONFIRM_RUN']);OLD=Path(os.environ['FC_SCALE_RUN'])
PUB=ROOT/'aggregate'; BIND=[os.environ['FC_SCALE_DATA_SHA'],'9a1b4ce']
N=4113

class GateError(Exception):pass

def require(ok,reason):
    if not ok:raise GateError(reason)

def signature(x):
    h=hashlib.sha256()
    def visit(o):
        if isinstance(o,dict):
            for k in sorted(o,key=str):visit(k);visit(o[k])
        elif isinstance(o,(list,tuple)):
            h.update(type(o).__name__.encode())
            for v in o:visit(v)
        elif isinstance(o,(torch.Tensor,np.ndarray)):
            arr=o.detach().cpu().contiguous().numpy() if isinstance(o,torch.Tensor) else o
            h.update(str((arr.shape,arr.dtype)).encode());h.update(arr.tobytes())
        else:h.update(repr(o).encode()+b'\0')
    visit(x);return h.hexdigest()

def state_at(m,o,ck,c,t):
    require(ck['step']==t and ck['config']==c and ck['binding']==[BIND[0],'6e9af53'],'historical binding')
    require(len(ck['history'])==t//N,'history length')
    m.load_state_dict(ck['model']);o.load_state_dict(ck['optimizer'])
    require(len(o.state)==len(list(m.parameters())),'optimizer parameter count')
    for p,s in o.state.items():
        require(int(s['step'])==t and s['exp_avg'].shape==p.shape and s['exp_avg_sq'].shape==p.shape,'AdamW state')
    torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])

def main(arm,seed):
    dest=ROOT/f'{arm}_{seed}';dest.mkdir(exist_ok=False);PUB.mkdir(exist_ok=True)
    c=config(arm);c['seed']=seed
    tag=dest.name
    configure_gpu();torch.cuda.set_per_process_memory_fraction(.98)
    oldrows=ensure();rows=read(DATA/'index.private.json');manifest=read(DATA/'receipt.json')
    assert sha(DATA/'receipt.json')==BIND[0] and len(rows)==len(oldrows) and all(all(r[k]==v for k,v in x.items()) for x,r in zip(oldrows,rows))
    for name,h in manifest['files'].items():assert sha(DATA/name)==h
    assert sha(Path('private/v2_baselines.private.json'))==manifest['parent_validation_denominators']
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    assert len(train)==N and len(val)==217
    cache=dev_data();tables=coordinates(T10)
    for k,h in [('validation','validation_data_sha256'),('second','validation_rest2_sha256')]:assert data_digest(cache[k])==CONTEXT[h]
    def fresh():
        m=make_model(c,'A2').cuda()
        return m,torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01)
    model,opt=fresh();seen=set();h=[];best=None;flags={};counts=parameter_counts(model)
    def batch(ep,pos,order):
        r=train[order[pos-1]]
        return update(model,opt,r,list(views(r,DATA,seen)),ep,(ep-1)*N+pos,c['lr'])
    def ordering(ep):
        return torch.randperm(N,generator=torch.Generator().manual_seed(11+ep)).tolist()
    def rates(ep,start,pos,t0,timer,phase):
        elapsed=time.monotonic()-t0
        tele=timer.finish()
        atomic_json(PUB/(tag+'_startup.json'),dict(host='AutoDL',arm=arm,seed=seed,stage=phase,epoch=ep,
            steps=pos-start,seconds=elapsed,minutes_per_epoch=elapsed/(pos-start)*N/60,
            process_MiB=max(process_mib(),tele['sampled_peak_MiB']),reserved_peak_MiB=torch.cuda.max_memory_reserved()/2**20,
            device_util=tele['device_util_percent'],process_sm=tele['process_sm_percent']))
    start_epoch=1;offset=0
    if seed==11:
        src=OLD/arm;check={'stage':'structural','source_last_sha256':sha(src/'last.pt') if (src/'last.pt').is_file() else None}
        # Never expose individual IDs or raw trajectories outside the data disk.
        try:
            require(check['source_last_sha256']==sha(src/'epoch_010.pt'),'last versus epoch 10')
            ck=torch.load(src/'last.pt',map_location='cpu',weights_only=False)
            state_at(model,opt,ck,c,10*N);h=ck['history'];best=ck['best']
            orig_sig=signature([ck['model'],ck['optimizer'],ck['torch_rng'],ck['cuda_rng'],ck['numpy_rng'],ck['python_rng']])
            del ck
            order=ordering(11);check['epoch11_order_sha256']=signature(order)
            model.train();first=[batch(11,i,order) for i in range(1,51)]
            cmp_sig=signature([model.state_dict(),opt.state_dict()])
            candidate=dest/'verified_candidate.pt'
            save_state(candidate,model,opt,c,10*N+50,h,{},best,BIND)
            check.update(stage='independent_replay',first50_signature=signature(first))
            atomic_json(PUB/(tag+'_resume.json'),check)
            ck=torch.load(src/'epoch_005.pt',map_location='cpu',weights_only=False);state_at(model,opt,ck,c,5*N);del ck
            # Additional measurements use saved checkpoints or the independently reproduced trajectory.
            def backfill(e):
                ed=dest/f'e{e:02}';ed.mkdir(exist_ok=True)
                result=hcp_eval(model,cache,tables,e,ed)
                require(np.allclose(result['E'],h[e-1]['hcp']['E'],atol=1e-6,rtol=0),'replay HCP')
                h[e-1]['hcp']['scaled_qk']=result['scaled_qk']
                if e in (5,10):
                    vr=internal_eval(model,val,seen,ed)
                    require(abs(vr['all']['E']-h[e-1]['v21']['all']['E'])<1e-6,'replay validation')
            backfill(5)
            for e in range(6,11):
                model.train();order=ordering(e);t0=time.monotonic();mon=Monitor() if e==6 else None
                logs={x['step']:x for x in map(json.loads,(src/f'steps_{e:02}.jsonl').read_text().splitlines())}
                for i in range(1,N+1):
                    res=batch(e,i,order);step=(e-1)*N+i
                    if step in logs:require(all(res[k]==logs[step][k] for k in ['loss','grad_norm_preclip','lr','event']),'replay update trace')
                    if i==200 and mon:rates(e,0,i,t0,mon,'continuation verification')
                backfill(e)
            boundary=signature([model.state_dict(),opt.state_dict(),torch.get_rng_state(),torch.cuda.get_rng_state(),np.random.get_state(),random.getstate()])
            require(boundary==orig_sig,'epoch10 state differs from uninterrupted reference')
            model.train();order=ordering(11);again=[batch(11,i,order) for i in range(1,51)]
            require(again==first and signature([model.state_dict(),opt.state_dict()])==cmp_sig,'first 50 updates mismatch')
            ck=torch.load(candidate,map_location='cpu',weights_only=False)
            model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
            np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng']);del ck
            start_epoch=11;offset=50
            with (dest/'steps_11.jsonl').open('w') as fp:fp.write(json.dumps(dict(step=41180,epoch=11,**first[-1]))+'\n')
            for name in ['best.pt','epoch_005.pt','epoch_010.pt']:shutil.copyfile(src/name,dest/name)
            check.update(stage='verified',exact_steps=50,boundary_signature=boundary)
        except (GateError,FileNotFoundError,KeyError,ValueError) as exc:
            check.update(stage='from_scratch',reason=str(exc));h=[];best=None;flags={}
            model,opt=fresh();start_epoch=1;offset=0
        atomic_json(PUB/(tag+'_resume.json'),check)
    for ep in range(start_epoch,21):
        start=offset if ep==start_epoch else 0
        model.train();order=ordering(ep);t0=time.monotonic();mon=Monitor() if ep==start_epoch else None
        with (dest/f'steps_{ep:02}.jsonl').open('a') as fp:
            for i in range(start+1,N+1):
                res=batch(ep,i,order);step=(ep-1)*N+i
                if res['event']:flags.setdefault(res['event'],dict(epoch=ep,step=step))
                if i%50==0 or i==N or res['event']:
                    fp.write(json.dumps(dict(epoch=ep,step=step,**res))+'\n');fp.flush()
                if mon and i==start+200:rates(ep,start,i,t0,mon,'training')
        ed=dest/f'e{ep:02}';ed.mkdir(exist_ok=True)
        hr=hcp_eval(model,cache,tables,ep,ed)
        vr=internal_eval(model,val,seen,ed) if ep%5==0 else None
        if h and h[-1]['hcp']['E'][1]-hr['E'][1]>5:flags.setdefault('drop_gt5',dict(epoch=ep))
        if ep==20 and hr['E'][1]<21.76:flags['final_below_pca']=dict(epoch=ep)
        h.append(dict(epoch=ep,updates=ep*N,hcp=hr,v21=vr,epoch_seconds=time.monotonic()-t0))
        # Re-evaluate the rule on the inherited early history as well.
        for prev,curr in zip(h,h[1:]):
            if prev['hcp']['E'][1]-curr['hcp']['E'][1]>5:
                flags['drop_gt5']=dict(epoch=curr['epoch']);break
        improved=vr is not None and (best is None or vr['all']['MSE']<best)
        if improved:best=vr['all']['MSE']
        last=dest/'last.pt';save_state(last,model,opt,c,ep*N,h,flags,best,BIND)
        for p in ([dest/f'epoch_{ep:03}.pt'] if ep%5==0 else [])+([dest/'best.pt'] if improved else []):
            tmp=p.with_suffix('.tmp');shutil.copyfile(last,tmp);tmp.replace(p)
        atomic_json(PUB/(tag+'_epochs.json'),dict(config=c,parameters=counts,history=h,flags=flags))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
