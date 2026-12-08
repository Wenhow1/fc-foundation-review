"""One bounded ten-epoch scale-sweep arm; stage 200 and resume without replaying steps."""
import collections
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from fcfoundation.training import atomic_checkpoint,atomic_json,data_digest
from gps_baseline_v1 import parameter_counts
from gps_capacity_run import make_model,process_mib
from gps_stability_run import evaluate
from v2_pretrain_preflight import T10,CONTEXT,configure_gpu,dev_data,ensure,mask,prepare_graph,predict,read,sha
from gps_capacity_run import coordinates
from v2_production_baselines import masks
from configs import DATA,RUN,RELEASE,GRID,config
from data import ATLAS,views
from telemetry import Monitor


def update(model,opt,person,items,epoch,t,peak):
    lr=peak*min(1,(t-1)/1667)
    opt.param_groups[0]["lr"]=lr
    opt.zero_grad(set_to_none=True)
    losses=[]
    for atlas,fc,xyz in items:
        mk=mask(person,atlas,fc,epoch)
        ij=mk.triu(1).nonzero().T
        pred=predict(model,prepare_graph(fc,mk,{"true":xyz},"A2").cuda(),ij.cuda())
        loss=(pred-fc[tuple(ij)].cuda()).square().mean()
        value=loss.item()
        if not math.isfinite(value):
            opt.zero_grad(set_to_none=True)
            return dict(loss=None,grad_norm_preclip=None,lr=lr,event="nonfinite_loss")
        losses.append(value)
        (loss/len(items)).backward()
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
    if not math.isfinite(norm):
        opt.zero_grad(set_to_none=True)
        return dict(loss=float(np.mean(losses)),grad_norm_preclip=None,lr=lr,event="nonfinite_gradient")
    opt.step()
    return dict(loss=float(np.mean(losses)),grad_norm_preclip=norm,lr=lr,event=None)


@torch.inference_mode()
def internal(model,rows,seen):
    original=masks()
    refs=read(Path("private/v2_baselines.private.json"))
    refs.update(read(DATA/"new_baselines.private.json"))
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    model.eval()
    with np.load(DATA/"new_masks.private.npz",allow_pickle=False) as new:
        for r in rows:
            ds,pid=r["dataset"],r["id"]
            for a,fc,xyz in views(r,DATA,seen):
                mk=torch.from_numpy(new[pid] if a==ATLAS and ds=="ADNI2" else original[ds,pid,a])
                ij=mk.triu(1).nonzero().T
                pred=predict(model,prepare_graph(fc,mk,{"true":xyz},"A2").cuda(),ij.cuda()).double()
                mse=float((pred-fc[tuple(ij)].cuda().double()).square().mean())
                den,pca=refs["|".join([ds,pid,a])]
                grp="HCP" if ds.startswith("HCP-") else "non-HCP"
                tags=["all","group/"+grp,"cell/"+ds+"/"+a]
                if pca is not None:tags.extend(["PCA-eligible/all","PCA-eligible/"+grp])
                for tag in tags:
                    groups[tag][ds,pid].append([mse,den,np.nan if pca is None else pca])
    results={}
    for name,group in groups.items():
        m,b,p=np.mean([np.mean(v,axis=0) for v in group.values()],axis=0)
        results[name]=dict(people=len(group),views=sum(map(len,group.values())),MSE=m,baseline_MSE=b,
                           E=100*(1-m/b),PCA_E=100*(1-p/b) if np.isfinite(p) else None)
    assert results["all"]["people"]==217 and results["all"]["views"]==672
    assert sum(k.startswith("cell/") for k in results)==26
    return results


def save_state(path,model,opt,c,t,hist,flags,best,bind):
    atomic_checkpoint(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),config=c,step=t,
        history=hist,flags=flags,best=best,binding=bind,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
        numpy_rng=np.random.get_state(),python_rng=random.getstate()))


def run(action,arm):
    c=config(arm)
    dest=RUN/arm;dest.mkdir(exist_ok=True)
    RELEASE.mkdir(exist_ok=True)
    configure_gpu()
    torch.cuda.set_per_process_memory_fraction(0.98)
    model=make_model(c,"A2").cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=c["lr"],weight_decay=.01)
    counts=parameter_counts(model)
    atomic_json(RELEASE/(arm+"_params.json"),counts)
    if action=="measure":
        # Engineering run, separate process/optimizer from all formal trajectories.
        rng=torch.Generator().manual_seed(31)
        ns=[116,246,349,379,416,264,200,391,368,268,116,416]
        for i,n in enumerate(ns):
            fc=torch.corrcoef(torch.randn(n,96,generator=rng));fc=(fc+fc.T)/2;fc.fill_diagonal_(1.)
            xyz=torch.rand(n,3,generator=rng)
            res=update(model,opt,{"dataset":"synthetic","id":"0"},[(str(n),fc,xyz)],1,i+1,c["lr"])
            assert res["event"] is None
        torch.cuda.synchronize()
        atomic_json(RELEASE/(arm+"_capacity.json"),dict(process_MiB=process_mib(),reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
        return
    manifest=read(DATA/"receipt.json")
    assert sha(DATA/"receipt.json")==os.environ["FC_SCALE_DATA_SHA"]
    for name,h in manifest["files"].items(): assert sha(DATA/name)==h
    assert sha(Path("private/v2_baselines.private.json"))==manifest["parent_validation_denominators"]
    for n,k in [('validation_masks.bin','parent_mask_file'),('validation_masks_index.json','parent_mask_index')]:
        assert sha(Path('private')/n)==manifest[k]
    old=ensure();rows=read(DATA/"index.private.json")
    assert len(old)==len(rows)==4330 and all({k:r[k] for k in p}==p for p,r in zip(old,rows))
    tr=[r for r in rows if r["split"]=="train"];val=[r for r in rows if r["split"]=="validation"]
    bind=[os.environ["FC_SCALE_DATA_SHA"],os.environ["FC_SCALE_PROTOCOL"]]
    step=0;hist=[];flags={};best=None;seen=set()
    last=dest/"last.pt"
    if action=="pilot": assert not last.exists() and not (dest/'pilot.pt').exists()
    else:
        ck=torch.load(last if last.exists() else dest/"pilot.pt",weights_only=False,map_location="cpu")
        assert ck["config"]==c and ck["binding"]==bind
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        step=ck["step"];hist=ck["history"];flags=ck["flags"];best=ck["best"]
        torch.set_rng_state(ck["torch_rng"]);torch.cuda.set_rng_state(ck["cuda_rng"])
        np.random.set_state(ck["numpy_rng"]);random.setstate(ck["python_rng"])
        del ck
    cache=dev_data();tables=coordinates(T10)
    for key,tag in [('validation','validation_data_sha256'),('second','validation_rest2_sha256')]:
        assert len(cache[key])==72 and data_digest(cache[key])==CONTEXT[tag]
    n=len(tr);assert n==4113
    devname=torch.cuda.get_device_name()
    for ep in range(step//n+1,11):
        start_pos=step%n
        order=torch.randperm(n,generator=torch.Generator().manual_seed(11+ep)).tolist()
        model.train();start=time.monotonic();timer=Monitor();view_count=0
        with (dest/f"steps_{ep:02}.jsonl").open("a") as stream:
            for pos in range(start_pos+1,n+1):
                step+=1;r=tr[order[pos-1]]
                items=list(views(r,DATA,seen));view_count+=len(items)
                rec=update(model,opt,r,items,ep,step,c["lr"])
                if rec["event"]:
                    event=flags.setdefault(rec["event"],dict(epoch=ep,step=step,count=0))
                    event["count"]+=1
                if pos%50==0 or pos==n or rec["event"]:
                    stream.write(json.dumps(dict(epoch=ep,step=step,**rec),allow_nan=False)+"\n");stream.flush()
                if action=="pilot" and step==200:
                    torch.cuda.synchronize();elapsed=time.monotonic()-start;tele=timer.finish()
                    mem=process_mib()
                    save_state(dest/"pilot.pt",model,opt,c,step,hist,flags,best,bind)
                    atomic_json(RELEASE/(arm+"_pilot.json"),dict(host="AutoDL",device=devname,steps=step,views=view_count,
                        seconds=elapsed,projected_train_min=elapsed*n/200/60,parameters=counts["total"],
                        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                        process_MiB=max(mem,tele["sampled_peak_MiB"]),**tele))
                    return
        torch.cuda.synchronize();train_sec=time.monotonic()-start;tele=timer.finish()
        hcp=evaluate(model,cache,tables,ep,dest)
        rest2=hcp["E"][1]
        if not math.isfinite(rest2):flags.setdefault("nonfinite_score",dict(epoch=ep))
        if rest2<21.76:flags.setdefault("below_PCA",dict(epoch=ep,REST2=rest2))
        if hist and hist[-1]["hcp"]["E"][1]-rest2>5:
            flags.setdefault("drop_gt5",dict(epoch=ep,previous=hist[-1]["hcp"]["E"][1],REST2=rest2))
        vr=internal(model,val,seen) if ep in (5,10) else None
        pilot_sec=read(RELEASE/(arm+"_pilot.json"))["seconds"] if ep==1 and start_pos==200 else 0.
        full=time.monotonic()-start+pilot_sec
        train_sec+=pilot_sec
        hist.append(dict(epoch=ep,updates=step,hcp=hcp,v21=vr,train_seconds=train_sec,epoch_seconds=full,
                         telemetry=tele,reserved_peak_MiB=torch.cuda.max_memory_reserved()/2**20))
        improve=vr is not None and (best is None or vr["all"]["MSE"]<best)
        if improve:best=vr["all"]["MSE"]
        save_state(last,model,opt,c,step,hist,flags,best,bind)
        import shutil
        for target in ([dest/f"epoch_{ep:03}.pt"] if ep%5==0 else [])+([dest/"best.pt"] if improve else []):
            tmp=target.with_suffix(".tmp");shutil.copyfile(last,tmp);tmp.replace(target)
        atomic_json(RELEASE/(arm+"_epochs.json"),dict(config=c,parameters=counts,history=hist,flags=flags))

if __name__=="__main__":
    run(sys.argv[1],sys.argv[2])
