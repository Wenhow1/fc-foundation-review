"""Train-only real CPU/GPU pilot for memory reservation, gradient flow and timing."""
import json
import math
import os
import subprocess
import sys
import time
import numpy as np
import torch
from common import *
from worker import data,model_factory,get_model,forward,predict
from report import distribution
from budget import Lease

def gpu_mib():
    rows=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True)
    return max([int(r.split(",")[1]) for r in rows.splitlines() if int(r.split(",")[0])==os.getpid()] or [0])

def run(device,rd):
    measured={}
    for task in ("asd","sz_cobre"):
        _,rows,folds,views=data(task)
        # Keep the entire outer fold 0 out of the pilot.
        idx=np.asarray(folds[1][:6])
        y=np.asarray([r["y"] for r in rows])
        measured[task]={}
        for method in (MODELS if rd==1 else ("probe","finetune")):
            f=model_factory(method,11,rd)
            if device=="cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            gps=method in ("scratch","finetune","probe")
            m=(f(True) if method=="probe" else get_model(method,f,len(views[0][0]),11)).to(device)
            if method=="probe":
                m.eval()
                def step():
                    with torch.inference_mode():
                        return torch.stack([m(views[i]).flatten() for i in idx])
            else:
                groups=([dict(params=m.encoder.parameters(),lr=1e-5),dict(params=m.head.parameters(),lr=1e-4)] if gps else m.parameters())
                opt=torch.optim.AdamW(groups,lr=1e-4)
                monitor=next(p for p in m.parameters() if p.requires_grad)
                before=monitor.detach().clone()
                def step():
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    for b in ([idx[i:i+1] for i in range(len(idx))] if gps else [idx]):
                        logits=forward(m,views,b,device)
                        target=torch.as_tensor(y[b],device=device)
                        loss=torch.nn.functional.cross_entropy(logits,target)
                        if method=="braingnn":
                            loss=loss+m.auxiliary(target,False)
                        (loss*len(b)/len(idx)).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    return logits.detach()
            times=[]
            for _ in range(2):
                start=time.monotonic()
                z=step()
                assert torch.isfinite(z).all()
                if device=="cuda":
                    torch.cuda.synchronize()
                times.append(time.monotonic()-start)
            if method!="probe":
                assert not torch.equal(before,monitor.detach())
                assert np.isfinite(predict(m,views,idx,device)).all()
                del opt,before,monitor
            else:
                assert z.shape==(len(idx),len(views[0][0])*512)
            reserved=0
            if device=="cuda":
                reserved=math.ceil(max(gpu_mib(),torch.cuda.max_memory_reserved()/2**20+700)*1.22+300)
            measured[task][method]=dict(seconds_per_person=times[-1]/len(idx),reserve_mib=reserved)
            print(task,method,measured[task][method],flush=True)
            del step,m,z
        del views
    y=np.array([0,1]*10)
    p=np.random.default_rng(24).random((20,2))
    a,s=distribution(y,p)
    assert np.isfinite(a).all() and (s-s==0).all()
    dump(OUTPUT/f"smoke_{device}_r{rd}.json",dict(device=device,round=rd,measurements=measured))
if __name__=="__main__":
    device=sys.argv[1]
    rd=int(sys.argv[2])
    if device=="cuda":
        with Lease(f"t30-r{rd}-gpu-pilot",rd):
            run(device,rd)
    else:
        run("cpu",rd)
