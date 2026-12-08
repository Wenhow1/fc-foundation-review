"""Evaluate signed graph-order hypotheses separately from participant overlap."""
import copy
import fcntl
import os
import sys
from pathlib import Path
from statistics import median

Q=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Q))
from task22.fm14 import gfm_dev as g
from common116 import fit_final, np, torch
from external16.metrics import boot, intervals
from external16.protocol import read, write

root=Q/'task25/private/brain-gfm'
root.mkdir(exist_ok=True,parents=True)

def encode_inputs(rows, atlas, index, permutation):
    seen=set()
    matrices=[g.atlas_fc(r,atlas,index,seen,None)[1] for r in rows]
    fc=torch.stack(matrices)[:,permutation][:,:,permutation]
    assert torch.isfinite(fc).all()
    return fc

def score_external(task,method,rows,p):
    ref=read(Q/'external16/scores/Pearson'/f'{task}.private.json')
    assert ref['keys']==[r['key'] for r in rows] and ref['y']==[r['y'] for r in rows]
    h1=read(Q/'common116/C3ns-s11-half'/f'external-{task}.private.json')
    assert ref['keys']==h1['keys'] and ref['y']==h1['y']
    scores=dict(model=p,Pearson=np.asarray(ref['p']),H1=np.asarray(h1['p']['b']))
    ft=root/f'ft-ext-{task}.private.json'
    if ft.exists():
        data=read(ft)
        assert ref['keys']==data['keys']
        scores['C3ns_finetuned']=np.asarray(data['p'])
    metrics,draw=boot(rows,scores)
    delta={k:dict(delta=(draw['model'][0]-v[0]).tolist(),ci=intervals(draw['model'][1:]-v[1:])) for k,v in draw.items() if k!='model'}
    write(Q/'task25'/f'brain-gfm-external-{task}-{method}.json',dict(n=len(rows),scores=metrics,paired=delta))

def run(task,method,dev,ext,index):
    atlas=g.TASKS[task]
    ix=g.signed_order(task,atlas)
    _,ref,lookup=g.panel(task,dev[task])
    rows=[lookup[k] for k in ref['keys']]
    groups=['adhd','nyu'] if task=='adhd' else [task]
    tr=encode_inputs(rows,atlas,index,ix)
    model=g.bound()
    folder=root/task/method
    folder.mkdir(exist_ok=True,parents=True)
    if method=='prompt':
        model.requires_grad_(False)
        model.encoder.graph_prompt.requires_grad_(True)
        model.classifier.requires_grad_(True)
    receipt=folder/'dev.private.json'
    if not receipt.exists():
        pred=g.frozen(model,tr,ref,atlas.lower()) if method=='frozen' else g.prompt(model,tr,ref,atlas.lower(),folder)
        write(receipt,dict(keys=ref['keys'],p=pred.tolist()))
    pred=np.asarray(read(receipt)['p'])
    ft=read(g.PRIVATE/f'paired-{task}.private.json')
    assert all(ft[k]==ref[k] for k in ('keys','y','site','fold'))
    write(Q/'task25'/f'brain-gfm-dev-{task}-{method}.json',g.compare(task,ref,pred,{'C3ns_finetuned':ft['p']['pretrained']}))
    testrows=[r for name in groups for r in ext[name]]
    test=encode_inputs(testrows,atlas,index,ix)
    fc=torch.cat((tr,test))
    n=len(rows)
    if method=='frozen':
        features=g.predict(model,fc,np.arange(len(fc)),atlas.lower(),encode=True).astype('float64')
        ps,_,_=fit_final(features,rows,testrows,task=='adhd')
    else:
        out=folder/'external.private.json'
        if not out.exists():
            labels=torch.tensor([r['y'] for r in rows+testrows])
            # Only development participants enter inner selection and refitting.
            selected=[g.training(copy.deepcopy(model),fc,labels,a,b,atlas.lower(),folder/'all-dev'/f'inner{i}',80,5,True)['epoch']
                      for i,(a,b) in enumerate(g.h.inner_partition(np.arange(n),np.array(ref['y']),np.array(ref['keys'])))]
            fit=g.training(copy.deepcopy(model),fc,labels,np.arange(n),np.arange(n,len(fc)),atlas.lower(),folder/'all-dev/refit',int(median(selected)),5,False)
            write(out,dict(keys=[r['key'] for r in testrows],p=fit['p']))
        ps=np.asarray(read(out)['p'])
    start=0
    for name in groups:
        chunk=np.asarray(ps[start:start+len(ext[name])]);start+=len(chunk)
        write(folder/f'{name}.private.json',dict(keys=[r['key'] for r in ext[name]],p=chunk.tolist()))
        score_external(name,method,ext[name],chunk)

if __name__=='__main__':
    import traceback
    os.umask(0o077)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dev,ext,index,_=g.cohorts()
        for method in ('frozen','prompt'):
            for task in ('asd','adhd','ucla'):
                try:
                    print(task,method,flush=True)
                    run(task,method,dev,ext,index)
                except Exception:
                    traceback.print_exc()
