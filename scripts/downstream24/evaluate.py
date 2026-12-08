"""One checkpoint, task, fold and/or method sweep. Private predictions stay at the compute site."""
import argparse
import csv
import importlib
from functools import partial
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from fcfoundation.training import atomic_checkpoint

from baselines import BrainGNN, DenseBaseline
from cohorts import SEED, TASKS, assign, check_folds, digest
from inputs import Encoder, blueprint, cohort
from statistics24 import intervals, linear, objective

METHODS=("probe","finetune","scratch","raw_linear","raw_krr","brainnetcnn","bnt","braingnn")
BASE=Path(os.environ["FC_DATA_ROOT"])
WORK=BASE/"task24_downstream"
PUBLIC=Path(__file__).resolve().parents[2]/"configs/downstream"


class GPSHead(nn.Module):
    def __init__(self,architecture,pretrained,n,outputs):
        super().__init__()
        self.encoder=architecture(pretrained)
        torch.manual_seed(SEED)
        self.head=nn.Linear(n*self.encoder.width,outputs)

    def forward(self,items):
        return self.head(torch.stack([self.encoder(view).flatten() for view in items]))


def deep(name, architecture, views, y, train, test, inner, reg, smoke, device, archive=None):
    gps=name in ("finetune","scratch")
    n=len(views[0][0])
    outputs=1 if reg else int(max(y[train]))+1
    batch_size=2 if gps else 4
    epochs=(1,2) if smoke else (5,15)
    rates=(.0001,.001)
    def new():
        torch.manual_seed(SEED)
        if gps:
            m=GPSHead(architecture,name=="finetune",n,outputs)
        elif name=="braingnn":
            m=BrainGNN(n,outputs)
        else:
            m=DenseBaseline(name,n,outputs)
        return m.to(device)
    def batch(m,ix):
        items=[views[i] for i in ix]
        return m(items if gps else torch.stack([v[0] for v in items]).to(device))
    @torch.no_grad()
    def predict(m,ix):
        m.eval()
        out=torch.cat([batch(m,ix[j:j+batch_size]) for j in range(0,len(ix),batch_size)])
        return (out[:,0] if reg else out.softmax(1)).cpu().numpy()
    def fit(ids,lr,end,validation=None):
        m=new()
        monitor=next(p for p in m.parameters() if p.requires_grad)
        before=monitor.detach().clone()
        opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
        criterion=nn.MSELoss() if reg else nn.CrossEntropyLoss()
        scores={}
        folder=None
        if not smoke:
            stage=f"inner_lr_{lr:g}" if validation is not None else "outer_refit"
            folder=archive/stage
            folder.mkdir(parents=True,exist_ok=False)
        updates=0
        losses=[]
        for epoch in range(1,end+1):
            m.train()
            order=np.random.default_rng(SEED+epoch).permutation(ids)
            batches=np.array_split(order,max(1,len(order)//batch_size))
            if smoke:
                batches=batches[:2]
            for ix in batches:
                opt.zero_grad(set_to_none=True)
                pred=batch(m,ix)
                labels=torch.as_tensor(y[ix],device=device)
                loss=criterion(pred[:,0],labels.float()) if reg else criterion(pred,labels.long())
                if name=="braingnn":
                    loss=loss+m.auxiliary(labels,reg)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite supervised loss")
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                updates+=1
                losses.append(loss.item())
            if validation is not None and epoch in epochs:
                scores[epoch]=objective(y[validation],predict(m,validation),reg)
            if folder is not None:
                last=folder/"last.pt"
                atomic_checkpoint(last,dict(model=m.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                                      lr=lr,updates=updates,scores=scores,train_indices=ids,
                                      validation_indices=validation,first_loss=losses[0],last_loss=losses[-1],
                                      rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device)
                                      if device=="cuda" else None))
                names=[]
                if epoch%5==0 or epoch==end:
                    names.append(f"epoch_{epoch:03}.pt")
                if (epoch in scores and epoch==max(scores,key=scores.get)) or (validation is None and epoch==end):
                    names.append("best.pt")
                for name_out in names:
                    # The next atomic save replaces last.pt without changing linked snapshots.
                    tmp=folder/(name_out+".tmp")
                    os.link(last,tmp)
                    tmp.replace(folder/name_out)
        if torch.equal(before,monitor.detach()):
            # For BNT the first parameter can be a frozen cluster center in some configurations.
            if gps:
                raise ValueError("Encoder did not update")
        return m,scores,dict(updates=updates,first_loss=losses[0],last_loss=losses[-1])
    tr,val=inner[0]
    best=None
    for lr in rates:
        _,scores,_=fit(tr,lr,max(epochs),val)
        for epoch,score in scores.items():
            if best is None or score>best[0]:
                best=score,lr,epoch
    _,lr,epoch=best
    m,_,receipt=fit(train,lr,epoch)
    return predict(m,test),dict(lr=lr,epochs=epoch,**receipt)


def run(args):
    import sklearn, torch_geometric
    reg=TASKS[args.task][1]=="regression"
    dest=args.out
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    spec,rows,folds,views=cohort(args.root,args.private,args.public,args.task)
    y=np.array([r["y"] for r in rows])
    methods=args.methods.split(",")
    if not set(methods)<=set(METHODS) or len(methods)!=len(set(methods)):
        raise ValueError("Unknown or repeated method")
    arch=None
    ck_hash=None
    if set(methods)&{"probe","scratch","finetune"}:
        ck_hash=digest(args.checkpoint)
        if args.encoder_factory:
            module,func=args.encoder_factory.split(":")
            arch=partial(getattr(importlib.import_module(module),func),args.checkpoint,SEED)
        else:
            cfg,arm,gate,weights=blueprint(args.checkpoint,args.architecture)
            def arch(pretrained):
                return Encoder(dict(cfg,seed=SEED),arm,gate,weights if pretrained else None)
    if args.encoder_factory and args.architecture:
        raise ValueError("Select an adapter or an explicit GPS architecture")
    if set(methods)&{"bnt","brainnetcnn"}:
        from prepare_baselines import prepare
        prepare(args.deps)
        sys.path.insert(0,str(args.deps))
    data={}
    if set(methods)&{"raw_linear","raw_krr"}:
        iu=np.triu_indices(len(views[0][0]),1)
        data["raw"]=np.stack([v[0].numpy()[iu] for v in views])
    if "probe" in methods:
        m=arch(True).to(args.device).eval()
        with torch.inference_mode():
            data["probe"]=np.stack([m(v).flatten().cpu().numpy() for v in views])
        del m
    chosen=range(5) if args.fold=="all" else [int(args.fold)]
    print(f"{args.task}: {len(rows)} people; folds {list(chosen)}",flush=True)
    reports=[]
    details={}
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    dest.chmod(0o700)
    header=["task","atlas","method","scope","fold","n_test","metric","estimate","ci_low","ci_high",
            "valid_bootstrap","checkpoint_sha256","freeze_sha256"]
    def report(name,fold,truth,pred):
        for metric,est,lo,hi,count in intervals(truth,pred,reg):
            reports.append(dict(zip(header,[args.task,spec["atlas"],name,"smoke" if args.smoke else "development",
                        fold,len(truth),metric,est,lo,hi,count,ck_hash if name in ("finetune","probe") else "",
                        digest(args.public/"freeze.json")])))
    for name in methods:
        all_idx,all_pred=[],[]
        for k in chosen:
            test=np.array(folds[k])
            train=np.setdiff1d(np.arange(len(rows)),test)
            local=[rows[i] for i in train]
            parts=assign(local,3,SEED+1,reg)
            check_folds(local,parts,reg)
            inner=[(np.setdiff1d(train,train[part]),train[part]) for part in parts]
            if name in ("probe","raw_linear","raw_krr"):
                X=data["probe" if name=="probe" else "raw"]
                p,params=linear(X,y,train,test,inner,reg,name=="raw_krr")
            else:
                p,params=deep(name,arch,views,y,train,test,inner,reg,args.smoke,args.device,
                              dest/"checkpoints"/f"{name}_{k}")
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite predictions")
            np.savez(dest/f"{name}_{k}.private.npz",keys=[rows[i]["key"] for i in test],y=y[test],p=p)
            details[f"{name}/{k}"]=dict(n_train=len(train),n_test=len(test),**params)
            report(name,k,y[test],p)
            all_idx.extend(test)
            all_pred.extend(p)
            print(name,k,params,flush=True)
        if args.fold=="all":
            report(name,"OOF",y[all_idx],np.asarray(all_pred))
    with (dest/"metrics.tsv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=header,delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(reports)
    source=Path(__file__).resolve().parent
    receipt=dict(source_sha256={p.name:digest(p) for p in sorted(source.glob("*.py"))},task=args.task,smoke=args.smoke,device=args.device,torch=torch.__version__,
                 pyg=torch_geometric.__version__,sklearn=sklearn.__version__,numpy=np.__version__,
                 checkpoint_sha256=ck_hash,encoder_factory=args.encoder_factory,
                 architecture_sha256=digest(args.architecture) if args.architecture else None,freeze_sha256=digest(args.public/"freeze.json"),selection=details)
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=TASKS,default="asd")
    p.add_argument("--fold",choices=["all","0","1","2","3","4"],default="all")
    p.add_argument("--methods",default=",".join(METHODS))
    p.add_argument("--checkpoint",type=Path,default=BASE/"task18_preflight_673aac7/runs/s11/epoch_020.pt")
    p.add_argument("--architecture",type=Path,help="Explicit GPS metadata for bare weights")
    p.add_argument("--encoder-factory",help="Custom module:function(checkpoint,seed,pretrained) -> encoder")
    p.add_argument("--root",type=Path,default=BASE/"coordinate_v2_task17/revision-6ibr87eg")
    p.add_argument("--private",type=Path,default=WORK/"private")
    p.add_argument("--public",type=Path,default=PUBLIC)
    p.add_argument("--deps",type=Path,default=WORK/"deps")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--smoke",action="store_true",help="two minibatches per candidate epoch, full outer fold")
    run(p.parse_args())
