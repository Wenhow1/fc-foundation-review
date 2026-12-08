"""One-layer GraphGPS from scratch with current inputs, development-only."""
from pathlib import Path
from functools import partial
import os
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'task7-stable'))
import dev20_features

gpu_entry = __name__=='__main__' and sys.argv[2:3] in (['measure'],['train'])
with patch.object(dev20_features,'setup_runtime',
                  partial(dev20_features.setup_runtime,cpu_only=not gpu_entry)):
    from head1207_features import BASE, D, TAG, f, h, legacy
from task21 import SUP
from train14 import single_layer
from v2_model import inputs
from seed12_metrics import paired_metrics, task_metrics

JOB = D/'jobs'/SUP
GRID = (.0001,.0003,.001)
TASKS = ('adhd','ucla')


def link(source, dest):
    temp = dest.with_suffix('.link')
    temp.unlink(missing_ok=True)
    os.link(source,temp)
    temp.replace(dest)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = single_layer()
        self.encoder.decoder = nn.Identity()
        self.encoder.projector = nn.Identity()
        self.encoder.predictor = nn.Identity()
        self.head = nn.Linear(264*1024,2)

    def forward(self, view):
        return self.head(self.encoder.encode([view])[0].reshape(1,-1))


def for_task(task):
    ref = h.read(D/'eval'/TAG/(task+'.private.json'))
    old = h.read(D.parent/'task7-l'/(task+'.private.json'))
    assert all(ref[k]==old[k] for k in ('keys','y','fold')) and ref['site']==old['sites']
    _, dev = h.roster(BASE/'development',task,False)
    rows,_ = f.approved_rows(BASE/'development',task)
    return ref,{r['key']: x for r,x in zip(dev,rows)}


def graphs_for(ref, rows, ids):
    graphs = {}
    seen = set()
    for i in ids:
        src = rows[ref['keys'][i]]
        atlas,fc,xyz = next(iter(legacy.e.w.views(dict(src,atlases=['Power264']),legacy.e.DATA,seen)))
        assert atlas=='Power264'
        graphs[i] = inputs(src['dataset']+'/'+atlas,fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)
    return graphs


def fit(folder, train, validation, end, y, graphs, lr, fold, mode, task, evaluation=None):
    folder.mkdir(parents=True,exist_ok=True)
    result = folder/'result.private.json'
    if mode=='train' and result.is_file():
        return h.read(result)
    last = folder/'last.pt'
    torch.manual_seed(11)
    device = 'cpu' if mode=='smoke' else 'cuda'
    model = Classifier().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    weights = torch.as_tensor(len(train)/(2*np.bincount(y[train],minlength=2)),
                              dtype=torch.float32,device=device)
    history = []
    if last.is_file():
        previous = torch.load(last,map_location='cpu',weights_only=False)
        assert previous['task']==task and previous['fold']==fold and previous['lr']==lr
        model.load_state_dict(previous['model'])
        opt.load_state_dict(previous['optimizer'])
        history = previous['history']
        torch.set_rng_state(previous['rng'])
        if device=='cuda':
            torch.cuda.set_rng_state(previous['cuda_rng'])

    @torch.inference_mode()
    def assess(indices):
        model.eval()
        logits = torch.cat([model(graphs[i]) for i in indices]).double()
        target = torch.as_tensor(y[indices],device=device)
        margin = (logits[:,1]-logits[:,0]).cpu().numpy()
        assert np.isfinite(margin).all()
        probability = logits.softmax(-1)[:,1].cpu().numpy()
        # Distinct margins can round to the same probability. This monotonic score
        # keeps the AUROC ordering and the same classification boundary.
        rank_score = .5+np.arctan(margin)/np.pi
        summary = h.metrics(y[indices],rank_score,.5)
        summary['loss'] = float(F.cross_entropy(logits,target))
        summary.update(logit_sd=float(margin.std()),probability_sd=float(probability.std()))
        return summary,rank_score,probability,margin

    for epoch in range(len(history)+1,end+1):
        started=time.monotonic()
        h.write(JOB/mode/'progress.json',dict(task=task,fold=fold+1,part=folder.name,epoch=epoch,time=time.time()))
        model.train()
        order = np.random.default_rng(11+fold*100+epoch).permutation(train)
        for j in range(0,len(order),4):
            group = order[j:j+4]
            opt.zero_grad(set_to_none=True)
            for i in group:
                logits = model(graphs[i])
                target = torch.tensor([int(y[i])],device=device)
                loss = weights[y[i]]*F.cross_entropy(logits,target)
                (loss/len(group)).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if mode=='measure':
                torch.cuda.synchronize()
                h.write(JOB/'measure/peak.json',dict(peak_reserved=torch.cuda.max_memory_reserved(),nodes=264,batch=4))
                return {}
            if mode=='train' and not (JOB/'train/first-lr.json').is_file():
                h.write(JOB/'train/first-lr.json',dict(actual=lr))
        row = dict(epoch=epoch,train=assess(train)[0],seconds=time.monotonic()-started)
        if len(validation):
            row['validation'] = assess(validation)[0]
        history.append(row)
        best = min(history,key=lambda r:r.get('validation',r['train'])['loss'])
        temp = last.with_suffix('.next')
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,task=task,
                        fold=fold,lr=lr,rng=torch.get_rng_state(),cuda_rng=(
                            torch.cuda.get_rng_state() if device=='cuda' else None)),temp)
        temp.replace(last)
        if best['epoch']==epoch:
            link(last,folder/'best.pt')
        if mode=='smoke' or epoch%5==0 or epoch==end:
            link(last,folder/f'epoch_{epoch:03}.pt')
        h.write(folder/'metrics.json',history)
        if mode=='train' and len(validation) and epoch-best['epoch']>=2:
            break
    best = min(history,key=lambda r:r.get('validation',r['train'])['loss'])
    out=dict(epoch=best['epoch'],loss=best.get('validation',best['train'])['loss'])
    if evaluation is not None:
        out['metrics'],score,probability,margin=assess(evaluation)
        out.update(p=score.tolist(),probability=probability.tolist(),margin=margin.tolist())
    if mode=='train':
        h.write(result,out)
    return out


def train_task(tag, mode):
    ref, rows = for_task(tag)
    y,folds,keys=(np.asarray(ref[k]) for k in ('y','fold','keys'))
    predictions=np.full(len(y),np.nan)
    probabilities=np.full(len(y),np.nan)
    margins=np.full(len(y),np.nan)
    graphs = graphs_for(ref,rows,range(len(y))) if mode=='train' else None
    for fold in range(5 if mode=='train' else 1):
        train,test = np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
        a,b = h.inner_partition(train,y,keys)[0]
        root = JOB/mode/tag/f'fold{fold}'
        if mode!='train':
            a,b=(np.r_[ix[y[ix]==0][:2],ix[y[ix]==1][:2]] for ix in (a,b))
            graphs = graphs_for(ref,rows,np.r_[a,b])
            fit(root/'restore',a,b,int(os.environ.get('THROUGH','2')),y,graphs,GRID[0],fold,mode,tag)
            return
        trials=[]
        for rate in GRID:
            result=fit(root/f'inner-{rate:g}',a,b,6,y,graphs,rate,fold,mode,tag)
            trials.append((result['loss'],rate,result['epoch']))
        _,rate,epoch = min(trials)
        r = fit(root/'refit',train,[],epoch,y,graphs,rate,fold,mode,tag,evaluation=test)
        predictions[test]=r['p']
        probabilities[test]=r['probability']
        margins[test]=r['margin']
        h.write(root/'outer.json',dict(chosen_lr=rate,best_epoch=epoch,metrics=r['metrics']))
    assert np.isfinite(predictions).all()
    target={**ref,'p':predictions.tolist()}
    a,b=task_metrics(target,target['p']),task_metrics(ref,ref['p'])
    h.write(JOB/'train'/f'{tag}.private.json',dict({k:target[k] for k in ('keys','fold','site','y')},
                p=probabilities.tolist(),logit=margins.tolist()))
    h.write(JOB/'train'/f'{tag}.json',dict(n=len(y),metrics=a.tolist(),reference=b.tolist(),
                delta=(a-b)[:2].tolist(),ci95=paired_metrics(target,ref)[:2]))


def verify():
    folder=JOB/'smoke/ucla/fold0/restore'
    history=h.read(folder/'metrics.json')
    assert [row['epoch'] for row in history]==[1,2]
    assert all(np.isfinite(r['validation']['loss']) and r['validation']['logit_sd']>0 for r in history)
    best=min(history,key=lambda r:r['validation']['loss'])['epoch']
    for name,epoch in (('epoch_001',1),('epoch_002',2),('last',2),('best',best)):
        ck=torch.load(folder/(name+'.pt'),map_location='cpu',mmap=True,weights_only=False)
        assert ck['history'][-1]['epoch']==epoch and ck['optimizer']['state']
        assert ck['task']=='ucla' and ck['fold']==0
    h.write(JOB/'smoke/restore-verified.json',dict(epochs=2,
             loss=[r['validation']['loss'] for r in history],best_epoch=best,
             logit_sd=[r['validation']['logit_sd'] for r in history],
             probability_sd=[r['validation']['probability_sd'] for r in history]))


if __name__=='__main__':
    tag,mode=sys.argv[1:3]
    assert tag==SUP
    if mode=='verify':
        verify()
    else:
        if mode!='smoke':
            assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
            budget = (int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20
            torch.cuda.set_per_process_memory_fraction(min(1,budget/torch.cuda.get_device_properties(0).total_memory))
        for task in TASKS if mode=='train' else ('ucla',):
            train_task(task,mode)
        if mode=='train':
            h.write(JOB/'train/done.json',dict(tasks=list(TASKS),seed=11))
