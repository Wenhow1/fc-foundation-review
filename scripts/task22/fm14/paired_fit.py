"""Same-capacity supervised fitting, paired by signed development people and folds."""
import math
import os
from pathlib import Path
from statistics import median
import sys

SELECTED_CUDA = os.environ.get('CUDA_VISIBLE_DEVICES','0')
D = Path(__file__).resolve().parent
Q = D.parents[1]
sys.path.insert(0,str(Q))

import numpy as np
import torch

if __name__=='__main__' and len(sys.argv)>2 and sys.argv[2] in ('measure','train'):
    # Some reused frozen-readout modules clear CUDA visibility on import.
    # Bind the scheduler's GPU before importing those CPU-only defaults.
    os.environ['CUDA_VISIBLE_DEVICES']=SELECTED_CUDA
    budget=(int(os.environ['V2_GPU_BUDGET_MIB'])-1024)*2**20
    capacity=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1,budget/capacity))

from common116 import cohorts
from external16.protocol import read, write
from task22.finetune_smoke import atomically_link, classifier, graphs, set_verified, step_lr
from task22.fm14.panel import PRIVATE, TASKS, compare, panel
from task22.heads22 import h
from task22.registry import OUT

RATES = (1e-3,5e-4,2e-4,1e-4,5e-5)
METHODS = ('pretrained','random')
BATCH = 4
PATIENCE = 8
F = torch.nn.functional


def chunks(ids):
    for j in range(0,len(ids),BATCH):
        yield ids[j:j+BATCH]


def split_draw(train,labels):
    rng=np.random.default_rng(11)
    return np.sort(np.concatenate([rng.choice(train[labels[train]==k],2,replace=False) for k in (0,1)]))


def score(model,bank,indices,y,sites,device):
    model.eval()
    with torch.inference_mode():
        logits=torch.cat([model([bank[i] for i in b]).cpu() for b in chunks(indices)])
    assert torch.isfinite(logits).all()
    truth=torch.tensor(y[indices],dtype=logits.dtype)
    probability=logits.sigmoid().numpy()
    loss=float(F.binary_cross_entropy_with_logits(logits,truth))
    return dict(n=len(indices),auc=float(h.metrics(y[indices],probability,.5)['AUC']),
                loss=loss),probability


def fit(method,bank,train,validation,y,site,rate,epochs,path,device,*,refit=False,smoke=False):
    path.mkdir(parents=True,exist_ok=True)
    receipt=path/'complete.private.json'
    if receipt.is_file():
        return read(receipt)
    model,_,_=classifier(method)
    model.set_stage('a',1,0)
    model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.01)
    largest_weights=len(train)/(2*np.bincount(y[train],minlength=2))
    weights=torch.as_tensor(largest_weights,device=device,dtype=torch.float32)
    y_device=torch.as_tensor(y,device=device,dtype=torch.float32)
    last=path/'last.pt'
    history,updates,best=[],0,None
    if last.is_file():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        assert ck['method']==method and ck['rate']==rate and ck['epochs']==epochs
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        history,updates,best=ck['history'],ck['updates'],ck['best']
        torch.set_rng_state(ck['rng'])
        if device=='cuda':
            torch.cuda.set_rng_state(ck['cuda_rng'])
    for epoch in range(len(history)+1,epochs+1):
        if best and not refit and epoch-best['epoch']>PATIENCE:
            break
        model.train()
        ordered=np.random.default_rng(11+epoch).permutation(train)
        for b in chunks(ordered):
            updates+=1
            for group in optimizer.param_groups:
                group['lr']=step_lr(rate,updates,math.ceil(len(train)/BATCH))
            optimizer.zero_grad(set_to_none=True)
            logits=model([bank[i] for i in b])
            loss=F.binary_cross_entropy_with_logits(logits,y_device[b],weight=weights[y_device[b].long()])
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        training,_=score(model,bank,train,y,site,device)
        if refit:
            evaluated=None
        else:
            evaluated,_=score(model,bank,validation,y,site,device)
        row=dict(epoch=epoch,step=updates,lr=optimizer.param_groups[0]['lr'],train=training,validation=evaluated)
        history.append(row)
        improved=not refit and (best is None or evaluated['loss']<best['loss'])
        if improved:
            best=dict(epoch=epoch,loss=evaluated['loss'])
        state=dict(method=method,rate=rate,epochs=epochs,model=model.state_dict(),optimizer=optimizer.state_dict(),
                   history=history,updates=updates,best=best,rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else None)
        set_verified(last,state)
        if improved:
            atomically_link(last,path/'best.pt')
        if epoch%5==0 or epoch==epochs or smoke:
            saved=path/f'epoch_{epoch:03}.pt'
            atomically_link(last,saved)
            if not smoke:
                for previous in path.glob('epoch_*.pt'):
                    if previous!=saved:
                        previous.unlink()
        write(path/'metrics.json',history)
        if smoke and epoch==1:
            return None
    if refit:
        evaluation,p=score(model,bank,validation,y,site,device)
        result=dict(epoch=epochs,p=p.tolist(),evaluation=evaluation)
    else:
        result=best
    if refit and not smoke:
        set_verified(path/'final-model.pt',dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()
                    if k.startswith(('head.','encoder.position.','encoder.network.','encoder.profiles.','encoder.layers.','encoder.norms.'))},
                    epoch=epochs,method=method,rate=rate))
    write(receipt,result)
    if not smoke:
        for artifact in [last,path/'best.pt',*path.glob('epoch_*.pt')]:
            artifact.unlink(missing_ok=True)
    return result


def entry(task,mode):
    dev,_,index,_=cohorts()
    roster,ref,bykey=panel(task,dev[task])
    registered={task:bykey}
    _,build,checkpoint=classifier('pretrained')
    folder=Q/'jobs'/f'FM14-{task}'/mode
    folder.mkdir(parents=True,exist_ok=True)
    y,fold,site,keys=(np.asarray(ref[k]) for k in ('y','fold','site','keys'))
    if mode in ('smoke','measure'):
        widest = {'AAL116':116,'CC200':200,'Power264':264}
        atlas=max(roster['atlas_order'],key=lambda a:widest[a]) if mode=='measure' else TASKS[task]
        ix=np.asarray(roster['views'][atlas])
        subset=np.intersect1d(np.flatnonzero(fold!=0),ix)
        learn,validation=h.inner_partition(subset,y,keys)[0]
        tr,va=split_draw(learn,y),split_draw(validation,y)
        bank=dict(zip(np.r_[tr,va],graphs(task,atlas,np.r_[tr,va],roster,registered,index,build),strict=True))
        if mode=='measure':
            torch.cuda.reset_peak_memory_stats()
            fit('pretrained',bank,tr,va,y,site,5e-5,1,folder/f'fit-{atlas}','cuda')
            torch.cuda.synchronize()
            write(folder/'peak.json',dict(peak_reserved=torch.cuda.max_memory_reserved(),n=len(tr),batch=BATCH,atlas=atlas,nodes=widest[atlas]))
            return
        for method in METHODS:
            path=folder/method
            fit(method,bank,tr,va,y,site,5e-5,2,path,'cpu',smoke=True)
            fit(method,bank,tr,va,y,site,5e-5,2,path,'cpu',smoke=True)
            rows=read(path/'metrics.json')
            assert [r['step'] for r in rows]==[1,2]
            for name in ('epoch_001','epoch_002','best','last'):
                ck=torch.load(path/f'{name}.pt',map_location='cpu',mmap=True,weights_only=False)
                assert ck['history']==rows[:ck['updates']] and ck['optimizer']['state']
        write(folder/'restore-verified.json',dict(epochs=2,methods=METHODS,outside_people=0))
        return

    all_predictions={m:np.full(len(y),np.nan) for m in METHODS}
    for atlas in roster['atlas_order']:
        ix=np.asarray(roster['views'][atlas])
        bank=dict(zip(ix,graphs(task,atlas,ix,roster,registered,index,build),strict=True))
        for outer in range(5):
            train=np.flatnonzero(fold!=outer)
            test=np.intersect1d(np.flatnonzero(fold==outer),ix)
            inner=[(np.intersect1d(a,ix),np.intersect1d(b,ix)) for a,b in h.inner_partition(train,y,keys)]
            train=np.intersect1d(train,ix)
            assert not set(test)&set(train)
            for method, predictions in all_predictions.items():
                path=folder/atlas/f'fold{outer}'/method
                trials=[]
                for rate in RATES:
                    results=[]
                    for split,(a,b) in enumerate(inner):
                        write(OUT/f'fm14-{task}-progress.json',dict(state='fitting',atlas=atlas,
                              outer_fold=outer+1,inner_fold=split+1,method=method,rate=rate))
                        results.append(fit(method,bank,a,b,y,site,rate,50,path/f'lr{rate:g}'/f'inner{split}','cuda'))
                    trials.append((float(np.mean([r['loss'] for r in results])),rate,
                                   int(median([r['epoch'] for r in results]))))
                _, rate, epochs=min(trials)
                write(path/'selection.json',dict(rate=rate,epochs=epochs,validation=trials))
                result=fit(method,bank,train,test,y,site,rate,epochs,path/'refit','cuda',refit=True)
                take=~np.isfinite(predictions[test])
                predictions[test[take]]=np.asarray(result['p'])[take]
    rows={}
    for name,p in all_predictions.items():
        assert np.isfinite(p).all()
        extra = {'同结构从头训练':all_predictions['random']} if name=='pretrained' else None
        rows[name]=compare(task,ref,p,extra)
    write(PRIVATE/f'paired-{task}.private.json',dict({k:ref[k] for k in ('keys','y','fold','site')},
                                                   p={k:v.tolist() for k,v in all_predictions.items()}))
    write(OUT/f'fm14-{task}-paired.json',rows)
    write(OUT/f'fm14-{task}-progress.json',dict(state='complete'))
    write(folder/'done.json',dict(state='complete',n=len(y)))


if __name__=='__main__':
    os.umask(0o077)
    tag,mode=sys.argv[1:3]
    task=tag.removeprefix('FM14-')
    assert task in TASKS and mode in ('smoke','measure','train')
    if mode!='smoke':
        os.environ['CUDA_VISIBLE_DEVICES']=SELECTED_CUDA
    entry(task,mode)
