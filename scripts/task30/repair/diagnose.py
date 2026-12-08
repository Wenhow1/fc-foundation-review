"""Development-only CC200 reference runs and a same-input training-horizon intervention."""
import ast
import csv
import os
import sys
import time
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score

from common import PRIVATE,RUN,OUTPUT,read,dump
from cohorts import digest
from baselines import DenseBaseline,BrainGNN
from fcfoundation.training import atomic_checkpoint
from budget import Lease

D=RUN/"repair"
DIAG=D/"diagnosis"
SRC=D/"upstream/bnt/source"
DATA=PRIVATE/"author_cc200.private.npz"

def dataset():
    receipt=read(DIAG/"cc200_preparation.json")
    assert digest(DATA)==receipt["private_sha256"]
    with np.load(DATA,allow_pickle=False) as z:
        x,y,site=z["fc"],z["y"],z["site"]
    assert len(x)==len(y)==receipt["counts"]["ok"] and x.shape[1:]==(200,200)
    assert np.isfinite(x).all() and np.all(x.diagonal(axis1=1,axis2=2)==0)
    return x,y,site

def split(site,rep):
    n=len(site)
    a,b=int(.7*n),int(.1*n)
    tr,remain=next(StratifiedShuffleSplit(1,train_size=a,test_size=n-a,random_state=42).split(np.zeros(n),site))
    # Reproduce the index assignment in the published loader, including the transposed val/test sizes.
    te,va=next(StratifiedShuffleSplit(1,test_size=n-a-b,random_state=1100+rep).split(np.zeros(len(remain)),site[remain]))
    return tr,remain[va],remain[te]

def upstream(path,names,env):
    tree=ast.parse((SRC/path).read_text())
    tree.body=[n for n in tree.body if getattr(n,"name",None) in names]
    assert {n.name for n in tree.body}==set(names)
    exec(compile("from __future__ import annotations\n"+ast.unparse(tree),str(SRC/path),"exec"),env)
    return env

@torch.no_grad()
def evaluate(m,x,y,ix,device):
    m.eval()
    logits=torch.cat([m(x[b].to(device)).cpu() for b in np.array_split(ix,max(1,int(np.ceil(len(ix)/16))))])
    p=logits.softmax(1)[:,1].numpy()
    if not np.isfinite(p).all():
        raise FloatingPointError("nonfinite scores")
    return dict(auc=float(roc_auc_score(y[ix],p)),loss=float(nn.functional.cross_entropy(logits,torch.from_numpy(y[ix]))),
                sd=float(p.std()),pos_fraction=float((p>=.5).mean()))

def author_training(m,x,y,tr,opt,device):
    # Run the authors' own epoch, optimizer schedule and mixup functions.
    import math,bisect
    env=dict(np=np,torch=torch,math=math,bisect=bisect)
    upstream("utils/accuracy.py",["accuracy"],env)
    upstream("utils/prepossess.py",["continus_mixup_data"],env)
    upstream("utils/meter.py",["TotalMeter"],env)
    upstream("components/lr_scheduler.py",["LRScheduler"],env)
    upstream("training/training.py",["Train"],env)
    trainer=object.__new__(env["Train"])
    # Both published classifiers ignore the time-series argument. No individual TS leave school.
    hot=nn.functional.one_hot(torch.as_tensor(y[tr]),2)
    trainer.train_dataloader=DataLoader(TensorDataset(torch.zeros(len(tr),1),x[tr],hot),batch_size=16,shuffle=True,drop_last=True)
    trainer.config=NS(preprocess=NS(continus=True),total_steps=int(np.ceil(len(tr)/16))*200)
    trainer.current_step=0
    trainer.loss_fn=nn.CrossEntropyLoss(reduction="sum")
    class NativeCall(nn.Module):
        def forward(self,ts,features):
            return m(features)
        def train(self,mode=True):
            m.train(mode)
            return super().train(mode)
    trainer.model=NativeCall()
    sched=env["LRScheduler"](trainer.config,NS(lr=1e-4,lr_scheduler=NS(mode="cos",base_lr=1e-4,target_lr=1e-5,warm_up_from=0.,warm_up_steps=0)))
    def epoch(k):
        trainer.init_meters()
        trainer.current_step=(k-1)*len(trainer.train_dataloader)
        trainer.train_per_epoch(opt,sched)
    return epoch

def run_model(method,recipe,rep,end,device="cuda"):
    x,y,site=dataset()
    if recipe=="horizon":
        from preflight import ROOT
        from cohorts import read_index
        with np.load(DATA,allow_pickle=False) as bank:
            ids=bank["keys"].tolist()
        allowed={r["id"]:r for r in read_index(ROOT) if r["dataset"]=="ABIDE-I" and "CC200" in r["atlases"]}
        for i,key in enumerate(ids):
            entry=allowed[key]
            path=ROOT/entry["cache"]
            assert digest(path)==entry["sha256"]
            with np.load(path,allow_pickle=False) as bank:
                x[i]=bank["fc_CC200"]
    x=torch.from_numpy(x)
    tr,va,te=split(site,rep)
    torch.manual_seed(1100+rep)
    np.random.seed(1100+rep)
    m=(BrainGNN(200,2) if method=="braingnn" else DenseBaseline(method,200,2)).to(device)
    if recipe=="author":
        opt=torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=1e-4)
        epoch=author_training(m,x,y,tr,opt,device)
    else:
        # Same task-30 optimizer, batch construction, clipping and model; only extend exposure.
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
        def epoch(k):
            m.train()
            for b in np.array_split(np.random.default_rng(24000+k).permutation(tr),max(1,len(tr)//4)):
                opt.zero_grad(set_to_none=True)
                target=torch.as_tensor(y[b],device=device)
                out=m(x[b].to(device))
                loss=nn.functional.cross_entropy(out,target)
                if method=="braingnn":
                    loss+=m.auxiliary(target,False)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
    tag=f"{method}-{recipe}-{rep}"
    dest=PRIVATE/"diagnosis"/tag
    dest.mkdir(parents=True,exist_ok=True)
    last=dest/"last.pt"
    curve=[]
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=False)
        m.load_state_dict(ck["model"]);opt.load_state_dict(ck["opt"]);curve=ck["curve"]
        torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state(ck["gpu"]);np.random.set_state(ck["np"])
    for k in range(len(curve)+1,end+1):
        epoch(k)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            curve.append(dict(epoch=k,train=evaluate(m,x,y,tr,device),validation=evaluate(m,x,y,va,device),lr=opt.param_groups[0]["lr"]))
        atomic_checkpoint(last,dict(model=m.state_dict(),opt=opt.state_dict(),curve=curve,rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),np=np.random.get_state()))
        if k%5==0 or k==end or curve[-1]["validation"]["auc"]==max(v["validation"]["auc"] for v in curve):
            for name in ([f"epoch_{k:03}.pt"] if k%5==0 or k==end else [])+(["best.pt"] if k==1 or curve[-1]["validation"]["auc"]>max(v["validation"]["auc"] for v in curve[:-1]) else []):
                tmp=dest/(name+".tmp");tmp.unlink(missing_ok=True);os.link(last,tmp);tmp.replace(dest/name)
        dump(DIAG/(tag+".curve.json"),curve)
    result=dict(method=method,recipe=recipe,repetition=rep,n=[len(tr),len(va),len(te)],epochs=end,
                final_train=curve[-1]["train"],final_val=curve[-1]["validation"],final_test=evaluate(m,x,y,te,device))
    if recipe=="horizon":
        # Fixed early-vs-late windows, identical trajectory and subjects, no test-set tuning.
        result["val_gain"]=float(np.mean([v["validation"]["auc"] for v in curve[-5:]])-np.mean([v["validation"]["auc"] for v in curve[3:6]]))
        result["loss_drop"]=float(np.mean([v["train"]["loss"] for v in curve[3:6]])-np.mean([v["train"]["loss"] for v in curve[-5:]]))
    dump(DIAG/(tag+".json"),result)

def main():
    tag="t30r-diagnosis"
    from budget import BudgetStop
    try:
        with Lease(tag,3):
            # First one default run and all three duration controls. Then the remaining default repeats.
            jobs=[("bnt","author",0,200)]+[(m,"horizon",0,30) for m in ("bnt","brainnetcnn","braingnn")]+[("bnt","author",i,200) for i in range(1,5)]
            for m,recipe,rep,end in jobs:
                if not (DIAG/f"{m}-{recipe}-{rep}.json").is_file():
                    run_model(m,recipe,rep,end)
    except BudgetStop:
        dump(DIAG/"gpu_stop.json",{"reason":"supplement exhausted during diagnosis"})
if __name__=="__main__":
    main()
