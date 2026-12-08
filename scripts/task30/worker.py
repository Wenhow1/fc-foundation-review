"""One queue allocation per task/method/seed; resume completed folds and training epochs."""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

from baselines import BrainGNN,DenseBaseline
from cohorts import SEED,assign,check_folds,digest
from evaluate import GPSHead
from inputs import Encoder,blueprint
from statistics24 import linear,objective
from fcfoundation.training import atomic_checkpoint
from common import *
from preflight import c5,data
from budget import BudgetStop,Lease

def model_factory(method,seed,round_no):
    if method not in ("scratch","probe","finetune","warmft"):
        return None
    if round_no==3:
        from candidate import s2_factory
        return s2_factory()
    if round_no==2:
        from winner import factory
        return factory()
    if method=="scratch":
        cfg=dict(width=512,layers=4,heads=8,seed=seed)
        return lambda pretrained:Encoder(cfg,"A2",{},None)
    cfg,arm,gate,weights=blueprint(c5(seed))
    assert (cfg["width"],cfg["layers"],cfg["heads"],cfg["seed"])==(512,4,8,seed)
    return lambda pretrained:Encoder(cfg,arm,gate,weights if pretrained else None)

def get_model(method,factory,n,seed):
    torch.manual_seed(seed)
    if method in ("finetune","scratch","warmft"):
        return GPSHead(factory,method!="scratch",n,2)
    if method=="braingnn":
        return BrainGNN(n,2)
    return DenseBaseline(method,n,2)

def forward(model,views,ix,device):
    items=[views[i] for i in ix]
    return model(items if isinstance(model,GPSHead) else torch.stack([v[0] for v in items]).to(device))

@torch.no_grad()
def predict(model,views,ix,device):
    model.eval()
    batch=1 if isinstance(model,GPSHead) else 4
    return torch.cat([forward(model,views,ix[j:j+batch],device).softmax(1).cpu()
                      for j in range(0,len(ix),batch)]).numpy()

def fit(method,factory,views,y,ids,val,rate,end,folder,device,seed,fold,progress,smoke=False,warm_features=None):
    underlying=method.removesuffix("fix")
    model=get_model(underlying,factory,len(views[0][0]),seed).to(device)
    gps=isinstance(model,GPSHead)
    groups=([dict(params=model.encoder.parameters(),lr=rate*.1),dict(params=model.head.parameters(),lr=rate)]
            if gps else model.parameters())
    opt=torch.optim.AdamW(groups,lr=rate,weight_decay=.01)
    folder.mkdir(parents=True,exist_ok=True)
    last=folder/"last.pt"
    hist=[]
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        hist=ck["hist"]
        torch.set_rng_state(ck["rng"])
        if device=="cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck
    elif method=="warmft":
        # Features are generated once with this round's untouched encoder. Only
        # the current fitting indices enter the head optimizer.
        head_opt=torch.optim.AdamW(model.head.parameters(),lr=1e-4,weight_decay=.01)
        for ep in range(3):
            order=np.random.default_rng(SEED+fold*100+ep).permutation(ids)
            for b in np.array_split(order,max(1,len(order)//16)):
                head_opt.zero_grad(set_to_none=True)
                logits=model.head(torch.as_tensor(warm_features[b],device=device))
                loss=nn.functional.cross_entropy(logits,torch.as_tensor(y[b],device=device))
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite head warmup")
                loss.backward()
                nn.utils.clip_grad_norm_(model.head.parameters(),1.,error_if_nonfinite=True)
                head_opt.step()
    def peak():
        return int(np.argmax([r["score"] for r in hist]))+1
    for epoch in range(len(hist)+1,end+1):
        if not method.endswith("fix") and val is not None and hist and len(hist)-peak()>=2:
            break
        started=time.monotonic()
        model.train()
        order=np.random.default_rng(24000+fold*100+epoch).permutation(ids)
        batches=np.array_split(order,max(1,len(order)//4))
        for batch in batches[:1] if smoke else batches:
            opt.zero_grad(set_to_none=True)
            # Individual backprop leaves one dense GPS graph resident at a time.
            for b in ([batch[i:i+1] for i in range(len(batch))] if gps else [batch]):
                logits=forward(model,views,b,device)
                target=torch.as_tensor(y[b],device=device,dtype=torch.long)
                loss=nn.functional.cross_entropy(logits,target)
                if underlying=="braingnn":
                    loss=loss+model.auxiliary(target,False)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                (loss*len(b)/len(batch)).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        score=objective(y[val],predict(model,views,val,device),False) if val is not None else None
        hist.append(dict(epoch=epoch,score=score,seconds=time.monotonic()-started))
        if not smoke:
            atomic_checkpoint(last,dict(model=model.state_dict(),opt=opt.state_dict(),hist=hist,rng=torch.get_rng_state(),
                                        cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None))
            names=[]
            if epoch%5==0 or epoch==end or (not method.endswith("fix") and val is not None and epoch-peak()>=2):
                names.append(f"epoch_{epoch:03}.pt")
            if (val is not None and epoch==peak()) or (val is None and epoch==end):
                names.append("best.pt")
            for name_out in names:
                tmp=folder/(name_out+".tmp")
                tmp.unlink(missing_ok=True)
                os.link(last,tmp)
                tmp.replace(folder/name_out)
        dump(progress,dict(state="running",fold=fold,stage=folder.name,**hist[-1]))
    return model,hist

def classify(method,factory,views,y,train,test,inner,folder,device,seed,k,progress,smoke,warm_features=None):
    scores=[]
    # Published task-24 architectures; paired GPS training grids are identical.
    rates=(1e-4,3e-4) if method in ("finetune","scratch","warmft") else (3e-4,1e-3)
    if method=="warmft":
        rates=(3e-5,1e-4)
    if method.endswith("fix"):
        rates=(3e-4,)
    tr,val=inner[0]
    for h in rates:
        m,hist=fit(method,factory,views,y,tr,val,h,1 if smoke else (30 if method.endswith("fix") else 6),folder/f"lr{h}",device,seed,k,progress,smoke,warm_features)
        scores.extend((e["score"],-e["epoch"],-h) for e in hist)
        del m
    _,epoch,h=max(scores)
    epoch,h=-epoch,-h
    m,_=fit(method,factory,views,y,train,None,h,epoch,folder/"refit",device,seed,k,progress,smoke,warm_features)
    pred=predict(m,views,test,device)
    return pred,dict(head_lr=h,encoder_lr=h*.1 if method in ("finetune","scratch","warmft") else None,epochs=epoch)

def evaluate(task,method,seed,round_no,device,smoke=False):
    spec,rows,folds,views=data(task)
    factory=model_factory(method,seed,round_no)
    job=name(task,method,seed,round_no)
    dest=PRIVATE/("smoke" if smoke else "fits")/job
    dest.mkdir(parents=True,exist_ok=True)
    progress=RUN/"progress"/(job+".json")
    y=np.array([r["y"] for r in rows])
    X=None
    if method in ("probe","warmft"):
        cache=dest/"features.npy"
        if not cache.is_file():
            encoder=factory(True).to(device).eval()
            with torch.inference_mode():
                xs=np.stack([encoder(v).flatten().cpu().numpy() for v in views])
            np.save(dest/"features.tmp.npy",xs)
            (dest/"features.tmp.npy").replace(cache)
            del encoder,xs
        X=np.load(cache,mmap_mode="r")
    for k,part in enumerate(folds):
        out=dest/f"fold{k}.npz"
        if out.exists():
            continue
        test=np.array(part)
        train=np.setdiff1d(np.arange(len(rows)),test)
        local=[rows[i] for i in train]
        parts=assign(local,3,SEED+1)
        check_folds(local,parts,False)
        inner=[(np.setdiff1d(train,train[v]),train[v]) for v in parts]
        if method=="probe":
            pred,params=linear(X,y,train,test,inner,False,False)
        else:
            pred,params=classify(method,factory,views,y,train,test,inner,dest/f"fold{k}",device,seed,k,progress,smoke,X)
        assert pred.shape==(len(test),2) and np.isfinite(pred).all()
        dump(dest/f"fold{k}.json",params)
        np.savez(dest/"partial.npz",keys=[rows[i]["key"] for i in test],y=y[test],p=pred)
        (dest/"partial.npz").replace(out)
        dump(progress,dict(state="running",completed_folds=k+1,atlas=spec["atlas"]))
    dump(progress,dict(state="complete",completed_folds=5))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=TASKS)
    p.add_argument("method",choices=(*MODELS,"warmft",*(m+"fix" for m in BASELINES)))
    p.add_argument("seed",type=int,choices=[11,12,13])
    p.add_argument("round",type=int,choices=[1,2])
    p.add_argument("--supplement",action="store_true")
    a=p.parse_args()
    job=name(a.task,a.method,a.seed,a.round)
    try:
        with Lease(job+("-repair" if a.supplement else ""),3 if a.supplement else a.round):
            evaluate(a.task,a.method,a.seed,a.round,"cuda")
    except BudgetStop:
        dump(RUN/"progress"/(job+".json"),dict(state="budget_exhausted",completed_folds=len(list((PRIVATE/"fits"/job).glob("fold*.npz")))))
