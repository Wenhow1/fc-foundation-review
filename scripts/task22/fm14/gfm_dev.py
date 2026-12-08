"""BrainGFM project adapter. Verified author ROI order is an explicit input."""
import copy
import os
from pathlib import Path
from statistics import median
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
Q=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Q))

import numpy as np
import torch
from common116 import atlas_fc, cohorts, native_lr
from external16.protocol import digest, read, write
from task22.fm14.gfm_audit import VENDOR, bound
from task22.fm14.panel import PRIVATE, TASKS, compare, panel
from task22.heads22 import h
from task22.registry import OUT

ATLAS_N={'AAL116':116,'Power264':264}


def signed_order(task,atlas):
    path=VENDOR/'signed-node-order.json'
    r=read(path)[task]
    assert r['atlas']==atlas
    original=VENDOR/r['official_order_file']
    local=VENDOR/r['project_order_file']
    assert digest(original)==r['official_order_sha256'] and digest(local)==r['project_order_sha256']
    source=read(original)['labels']
    project=read(local)['labels']
    assert len(set(source))==len(set(project))==ATLAS_N[atlas] and set(source)==set(project)
    ix=np.asarray([project.index(k) for k in source])
    assert sorted(ix.tolist())==list(range(ATLAS_N[atlas]))
    return ix


def predict(model,fc,ids,atlas,encode=False):
    outputs=[]
    model.eval()
    with torch.inference_mode():
        for chunk in np.array_split(ids,max(1,(len(ids)+15)//16)):
            x=fc[chunk]
            if encode:
                outputs.append(model.encoder(x,(x>.3).int(),atlas,'none'))
            else:
                outputs.append(model(x,(x>.3).int(),atlas,'none').softmax(1)[:,1])
    return torch.cat(outputs).cpu().numpy()


def frozen(model,fc,ref,atlas):
    labels,site,fold,keys=(np.asarray(ref[k]) for k in ('y','site','fold','keys'))
    features=predict(model,fc,np.arange(len(labels)),atlas,encode=True).astype('float64')
    return native_lr(features@features.T,labels,site,fold,keys,keys,np.ones(len(keys),dtype=bool))[0]


def training(model,fc,labels,train,valid,atlas,folder,epochs,fold,inner):
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'done.private.json'
    if receipt.is_file():
        return read(receipt)
    device=os.environ.get('GFM_PROMPT_DEVICE','cpu')
    model=model.to(device)
    fc=fc.to(device)
    loss_labels=labels.to(device)
    torch.manual_seed(11+fold)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,betas=(.9,.999),weight_decay=.1)
    loss=torch.nn.CrossEntropyLoss()
    history=[]
    last=folder/'last.pt'
    if last.is_file():
        old=torch.load(last,map_location='cpu',weights_only=True)
        model.load_state_dict(old['model'])
        optimizer.load_state_dict(old['optimizer'])
        history=old['history']
        torch.set_rng_state(old['rng'])
        if device=='cuda' and 'cuda_rng' in old:
            torch.cuda.set_rng_state(old['cuda_rng'])
    for epoch in range(len(history)+1,epochs+1):
        model.train()
        order=np.random.default_rng(11+100*fold+epoch).permutation(train)
        for part in np.array_split(order,max(1,(len(order)+15)//16)):
            x=fc[part]
            optimizer.zero_grad(set_to_none=True)
            objective=loss(model(x,(x>.3).int(),atlas,'none'),loss_labels[part])
            assert torch.isfinite(objective)
            objective.backward()
            optimizer.step()
        train_p=predict(model,fc,train,atlas)
        row=dict(epoch=epoch,train=h.metrics(labels[train].numpy(),train_p,.5))
        if inner:
            p=predict(model,fc,valid,atlas)
            row['validation']=h.metrics(labels[valid].numpy(),p,.5)
        history.append(row)
        tmp=folder/'last.next'
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                        history=history,rng=torch.get_rng_state(),
                        **({'cuda_rng':torch.cuda.get_rng_state()} if device=='cuda' else {})),tmp)
        tmp.replace(last)
        write(folder/'curves.json',history)
    if inner:
        best=min(history,key=lambda r:r['validation']['loss'])
        out=dict(epoch=best['epoch'],loss=best['validation']['loss'])
    else:
        out=dict(p=predict(model,fc,valid,atlas).tolist())
    write(receipt,out)
    last.unlink(missing_ok=True)
    return out


def prompt(model,fc,ref,atlas,folder):
    labels,fold,keys=(np.asarray(ref[k]) for k in ('y','fold','keys'))
    y=torch.as_tensor(labels,dtype=torch.int64)
    p=np.full(len(y),np.nan)
    for outer in range(5):
        train=np.flatnonzero(fold!=outer)
        test=np.flatnonzero(fold==outer)
        inner=[]
        for j,(a,b) in enumerate(h.inner_partition(train,labels,keys)):
            assert not set(test)&(set(a)|set(b))
            inner.append(training(copy.deepcopy(model),fc,y,a,b,atlas,folder/f'fold{outer}'/f'inner{j}',
                                  80,outer,True))
        epochs=int(median(r['epoch'] for r in inner))
        result=training(copy.deepcopy(model),fc,y,train,test,atlas,folder/f'fold{outer}'/'refit',
                         epochs,outer,False)
        p[test]=result['p']
    return p


def run(task,method):
    atlas=TASKS[task]
    permutation=signed_order(task,atlas)
    dev,_,index,_=cohorts()
    _,ref,bykey=panel(task,dev[task])
    seen=set()
    matrices=[]
    for key in ref['keys']:
        _,raw,_=atlas_fc(bykey[key],atlas,index,seen,None)
        matrices.append(raw[permutation][:,permutation])
    fc=torch.stack(matrices)
    model=bound()
    assert model is not None
    folder=PRIVATE/'gfm-dev'/task/method
    values=(frozen(model,fc,ref,atlas.lower()) if method=='frozen'
            else prompt(model,fc,ref,atlas.lower(),folder))
    assert np.isfinite(values).all()
    write(folder/'probabilities.private.json',dict({k:ref[k] for k in ('keys','y','site','fold')},
                                                  p=values.tolist()))
    write(OUT/f'fm14-{task}-gfm-{method}.json',compare(task,ref,values))


def smoke():
    model=bound()
    assert model is not None
    g=torch.Generator().manual_seed(11)
    x=torch.randn((8,116,116),generator=g)*.2
    x=(x+x.transpose(1,2))/2
    x.diagonal(dim1=1,dim2=2).fill_(1.)
    y=torch.tensor([0,1]*4)
    a,b=np.arange(4),np.arange(4,8)
    folder=PRIVATE/'gfm-dev'/'synthetic'
    score=training(model,x,y,a,b,'aal116',folder,2,0,True)
    assert 1<=score['epoch']<=2 and np.isfinite(score['loss'])
    write(OUT/'fm14-gfm-adapter-smoke.json',dict(state='complete',synthetic=True,epochs=2,
                                                 score_fields=('epoch','loss')))


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['smoke']:
        smoke()
    else:
        task,method=sys.argv[1:3]
        assert task in TASKS and method in ('frozen','prompt')
        run(task,method)
