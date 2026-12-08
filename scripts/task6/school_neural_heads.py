"""Frozen original Clean/full E20: nested H2/H3 on development people only."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import log_loss, roc_auc_score
import dev20_h1 as h1

ROOT = Path(__file__).resolve().parent
MANIFEST = "39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66"
PARAMS = {"H2": (.2, .5), "H3": (16, 32)}
BATCH = 32


class Head(nn.Module):
    def __init__(self, name, param):
        super().__init__()
        self.name, self.param = name, param
        if name == "H2":
            self.mlp = nn.Sequential(nn.Flatten(), nn.Linear(7424,64), nn.LayerNorm(64),
                                     nn.ReLU(),nn.Dropout(param),nn.Linear(64,1))
        else:
            self.mlp = nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,32),nn.ReLU())
            self.score = nn.Linear(32,1)
            self.readout = nn.Linear(32,1)

    def forward(self, x, support):
        if self.name == "H2":
            return self.mlp(x).flatten(), None
        z = self.mlp(x)
        scores = self.score(z).squeeze(-1).masked_fill(~support, -torch.inf)
        vals, ids = scores.topk(self.param, dim=1)
        assert torch.isfinite(vals).all()
        pooled = (z.gather(1,ids[:,:,None].expand(-1,-1,32))*vals.softmax(1)[:,:,None]).sum(1)
        return self.readout(pooled).flatten(), ids


def arrays(projected, mode, tr):
    z, owners, mask, _ = projected
    values, ids, weights = h1.representations(z,owners,mask,mode)
    if mode == "R":
        mask = np.logical_or.reduceat(mask, np.unique(owners,return_index=True)[1],axis=0)
    ti = np.isin(ids,tr)
    mu = np.average(values[ti],axis=0,weights=weights[ti])
    v = values - mu.astype(np.float32)
    scale = np.sqrt(np.average((v[ti]**2).sum(1),weights=weights[ti])).clip(1e-6)
    return (torch.from_numpy((v/np.float32(scale)).astype(np.float32,copy=False).reshape(-1,116,64)),torch.from_numpy(mask),
            ids,torch.tensor(weights,dtype=torch.float32))


def fit(args, folder, arr, y, tr, ev, param, epochs, inner):
    done = folder/'result.json'
    if done.is_file() and args.mode!='smoke':
        return h1.read(done)
    folder.mkdir(parents=True,exist_ok=True)
    device = args.device
    x, mask, owner, weights = arr
    train = np.flatnonzero(np.isin(owner,tr))
    labels = torch.tensor(y[owner],dtype=torch.float32)
    torch.manual_seed(11)
    model = Head(args.head,param).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history, best, bestprob = [], None, None
    last = folder/'last.pt'
    if last.exists():
        ck = torch.load(last,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        history,best,bestprob = ck['history'],ck['best'],ck['bestprob']
        torch.set_rng_state(ck['rng'])
        if device=='cuda':
            torch.cuda.set_rng_state(ck['gpu_rng'])
    @torch.no_grad()
    def predict(person, explain=False):
        model.eval()
        indices = np.flatnonzero(np.isin(owner,person))
        prob, top = [], []
        for start in range(0,len(indices),BATCH):
            i = indices[start:start+BATCH]
            logits, ids = model(x[i].to(device),mask[i].to(device))
            prob.extend(logits.sigmoid().cpu().numpy().tolist())
            if explain and ids is not None:
                top.extend((ids.cpu().numpy()+1).tolist())
        p=h1.average_person(np.array(prob),owner[indices],person)
        return p,top,indices
    def scores(person,p):
        return dict(n=len(person), loss=float(log_loss(y[person],p,labels=[0,1])),auc=float(roc_auc_score(y[person],p)))
    for epoch in range(len(history)+1,epochs+1):
        if inner and best and len(history)-best>=20: break
        model.train()
        order = np.random.default_rng(11+epoch).permutation(train)
        for j in range(0,len(order),BATCH):
            idx = order[j:j+BATCH]
            opt.zero_grad(set_to_none=True)
            logits,_ = model(x[idx].to(device),mask[idx].to(device))
            per = nn.functional.binary_cross_entropy_with_logits(logits,labels[idx].to(device),reduction='none')
            loss = (per*weights[idx].to(device)).mean()
            if not torch.isfinite(loss): raise ValueError('Nonfinite supervised loss')
            loss.backward()
            opt.step()
            if args.mode=='measure':
                torch.cuda.synchronize()
                h1.write(args.root/'peak.json',dict(reserved_mib=torch.cuda.max_memory_reserved()/2**20))
                return
        row=dict(epoch=epoch,train=scores(tr,predict(tr)[0]))
        if inner:
            p=predict(ev)[0]
            row['validation']=scores(ev,p)
        history.append(row)
        improved=not inner or best is None or row['validation']['loss']<history[best-1]['validation']['loss']
        if improved:
            best=epoch
            if inner: bestprob=p.tolist()
        tmp=folder/'last.tmp'
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                        gpu_rng=torch.cuda.get_rng_state() if device=='cuda' else None,
                        history=history,best=best,bestprob=bestprob),tmp)
        tmp.replace(last)
        if improved:
            link=folder/'best.tmp'
            link.unlink(missing_ok=True)
            os.link(last,link);link.replace(folder/'best.pt')
        h1.write(folder/'history.json',history)
        if (args.root/'yield.flag').exists(): raise SystemExit(75)
    if inner:
        result=dict(best=best,prob=bestprob,ids=ev.tolist(),loss=history[best-1]['validation']['loss'])
    else:
        p, top, ix=predict(ev,True)
        result=dict(best=best,prob=p.tolist(),ids=ev.tolist(),top_ids_1_based=top,
                    top_view_indices=ix.tolist(),top_view_owners=owner[ix].tolist())
    h1.write(done,result)
    return result


def run(args):
    task_order=('ucla','adhd','asd') if args.mode=='train' else ('ucla',)
    for task in task_order:
        manifest,rows=h1.roster(ROOT,task,args.mode=='smoke')
        if h1.digest((ROOT/'manifest.json').read_bytes())!=MANIFEST: raise ValueError('Unexpected development roster')
        x,owner,support,sha=h1.source_bank(ROOT,rows)
        if args.mode!='smoke' and sha!=h1.read(ROOT/'results'/task/'done.json')['bank_sha256']:
            raise ValueError('Frozen features differ from the verified H1 features')
        y=np.array([r['y'] for r in rows]);folds=np.array([r['fold'] for r in rows])
        groups=np.array([r['key'] for r in rows])
        for fold in (range(5) if args.mode=='train' else (0,)):
            tr,te=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
            base=args.root/args.mode/task/f'fold{fold}'
            if args.mode=='train' and (base/'scores.json').exists(): continue
            parts=h1.inner_partition(tr,y,groups)
            grid=PARAMS[args.head]
            modes=h1.MODES
            selections={}
            for k,(a,b) in enumerate(parts):
                h1.write(args.root/'progress.json',dict(task=task,fold=fold,inner=k,phase=args.mode,time=time.time()))
                proj=h1.transformed_views(x,owner,support,a,b)
                for mode in modes:
                    ar=arrays(proj,mode,a)
                    for param in grid:
                        res=fit(args,base/f'inner{k}'/mode/str(param),ar,y,a,b,param,args.through,True)
                        if args.mode in ('smoke','measure'): return
                        selections.setdefault((mode,param),[]).append(res)
            proj=h1.transformed_views(x,owner,support,tr,te)
            scores=[]
            for mode in modes:
                param=min(grid,key=lambda p:np.mean([r['loss'] for r in selections[mode,p]]))
                parts=selections[mode,param]
                end=int(np.median([r['best'] for r in parts]))
                oof=np.full(len(y),np.nan)
                for r in parts:oof[r['ids']]=r['prob']
                cut=h1.threshold(y[tr],oof[tr])
                res=fit(args,base/'refit'/mode,arrays(proj,mode,tr),y,tr,te,param,end,False)
                h1.write(base/(mode+'.private.json'),dict(task=task,head=args.head,seed=11,fold=fold,fusion=mode,
                         config=param,epoch=end,people=groups[te].tolist(),y=y[te].tolist(),**res))
                scores.append(dict(fusion=mode,param=param,epochs=end,**h1.metrics(y[te],res['prob'],cut)))
            h1.write(base/'scores.json',scores)
    h1.write(args.root/'done.json',dict(head=args.head,manifest=MANIFEST))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('head',choices=PARAMS)
    p.add_argument('mode',choices=('smoke','measure','train'))
    p.add_argument('--through',type=int,default=200)
    p.add_argument('--cap',type=int,default=2048)
    args=p.parse_args()
    os.umask(0o077)
    args.root=ROOT/args.head
    args.root.mkdir(exist_ok=True)
    args.device='cpu' if args.mode=='smoke' else 'cuda'
    torch.set_num_threads(1)
    if args.device=='cuda':
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction((args.cap-1024)*2**20/total)
    run(args)
