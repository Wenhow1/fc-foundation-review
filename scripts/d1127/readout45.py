"""Matched-person, same-fold pooled vs primary-atlas readouts on frozen E2 or D."""
import json,os,sys,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss,roc_curve
from sklearn.model_selection import StratifiedKFold
import screen as s
import design
import experiment as study
from inputs import SelfPairReadout
from any_fits import coordinates
from person_scores import collect,save

b=s.BASE
audit=b/'slots45/output'
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(p)

@lru_cache(None)
def matrix(cell):
    entry=json.loads((audit/'partial-index.json').read_text())[cell];p=audit/entry['file']
    assert s.e.sha(p)==entry['sha256']
    w=np.load(p);den=w.sum(0)
    return torch.from_numpy((w/np.where(den,den,1)).T.astype('float32')),torch.from_numpy((den==0).astype('float32'))

def score(g,y,blocks,v,capture=None):
    n=len(y);preds=[];labels=[];hard=[];losses=[]
    def fit(tr,ev,c):
        src=np.concatenate([tr+i*n for i in range(v)])
        dst=np.concatenate([ev+i*n for i in range(v)])
        *_,a,z=coordinates(g,src,dst)
        lr=LogisticRegression(C=c,max_iter=600).fit(a,y[src%n])
        return (lr.predict_proba(z)[:,1].reshape(v,-1).mean(0),
                lr.predict_proba(a)[:,1].reshape(v,-1).mean(0))
    for fold,te in enumerate(blocks):
        te=np.asarray(te);tr=np.setdiff1d(np.arange(n),te)
        bank={}
        for c in (.01,1.,100.):
            inn=np.full(len(tr),np.nan)
            for ti,vi in StratifiedKFold(3,shuffle=True,random_state=25).split(tr,y[tr]):
                inn[vi]=fit(tr[ti],tr[vi],c)[0]
            bank[c]=inn
        c=max(bank,key=lambda k:roc_auc_score(y[tr],bank[k]))
        fpr,tpr,thr=roc_curve(y[tr],bank[c]);cut=thr[np.argmax(tpr-fpr)]
        p,train=fit(tr,te,c)
        losses.append(dict(fold=fold,n_train=len(tr),n_test=len(te),C=c,train_loss=log_loss(y[tr],train),inner_loss=log_loss(y[tr],bank[c]),outer_loss=log_loss(y[te],p)))
        if capture is not None: capture(fold,te,p)
        labels.extend(y[te]);preds.extend(p);hard.extend(p>=cut)
    y=np.array(labels);h=np.asarray(hard);sens=h[y==1].mean();spec=(~h[y==0]).mean()
    return dict(n=len(y),AUROC=roc_auc_score(y,preds),ACC=(y==h).mean(),BA=(sens+spec)/2,sensitivity=sens,specificity=spec,losses=losses)

@torch.no_grad()
def run(arm,requested,gram_out=None,features_out=None):
    torch.set_num_threads(1)
    index=json.loads((audit/'partial-index.json').read_text())
    ck=torch.load(b/arm/'train/epoch_020.pt',map_location='cpu',weights_only=False)
    assert ck['step']==82260
    cfg=ck['config']
    factory,graph=(s.ScreenModel,s.graph) if arm=='E2' else (design.Design,design.graph)
    model=factory(cfg);s.configure_encoder(model.encoder,qk_norm=True)
    model.load_state_dict(ck['model']);model.encoder.decoder=SelfPairReadout();model.eval()
    out=features_out or gram_out or b/'slots45'/arm
    out.mkdir(exist_ok=True,parents=True)
    for task in requested:
        dest=out/(task+'.json')
        replay=os.environ.get('REPLAY45')=='1'
        if dest.exists() and not replay:continue
        original=json.loads(dest.read_text()) if replay else None
        rows,folds=study.cohort(task);aa=study.atlases(task)
        n=len(rows);width=cfg['width'];y=np.array([r['y'] for r in rows])
        needed={r['ds']+'/'+a for r in rows for a in aa}
        assert needed<=set(index),sorted(needed-set(index))
        methods=['slots','flat'] if gram_out is not None else ['mean','slots','flat']
        arr={}
        for i,row in enumerate(rows):
            for j,(atlas,(fc,xyz,cell)) in enumerate(study.views(row,aa).items()):
                assert atlas==aa[j]
                g=graph(cfg,cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
                h=model(g,torch.arange(len(fc)).expand(2,-1)).reshape(len(fc),width)
                w,empty=matrix(cell)
                vals={'mean':h.mean(0),'slots':torch.cat(((w@h).flatten(),empty))}
                if j==0 and 'flat' in methods:vals['flat']=h.flatten()
                for name,x in vals.items():
                    if name not in methods:continue
                    v=1 if name=='flat' else len(aa)
                    if name not in arr:
                        arr[name]=np.lib.format.open_memmap(out/f'{task}-{name}.scratch.npy',mode='w+',dtype='float32',shape=(n*v,len(x)))
                    arr[name][j*n+i]=x.numpy()
        if features_out is not None:
            for name, x in arr.items():
                x.flush()
                (out/f'{task}-{name}.scratch.npy').replace(out/f'{task}-{name}.npy')
            write(dest,dict(checkpoint=s.e.sha(b/arm/'train/epoch_020.pt'),people=n,atlases=aa))
            continue
        results={}
        for name,x in arr.items():
            g=np.zeros((len(x),len(x)),float)
            for col in range(0,x.shape[1],256):
                z=np.array(x[:,col:col+256],dtype=float);g+=z@z.T
            if gram_out is not None:
                np.save(out/f'{task}-{name}-gram.npy',g)
                continue
            plans={'fivefold':folds}
            if task=='asd':plans['UM1-YALE']=[np.flatnonzero([r['site'] in ('UM_1','YALE') for r in rows])]
            for method in ([name] if name=='mean' else [name,name+'-MLP-0.2',name+'-MLP-0.5']):
                results[method]={}
                for protocol,blocks in plans.items():
                    records=[]
                    def capture(f,te,p):
                        records.extend(collect(rows,f,te,p))
                    if method==name:
                        val=score(g,y,blocks,len(x)//n,capture)
                    else:
                        from mlp45 import evaluate
                        with torch.enable_grad():
                            val=evaluate(g,y,blocks,len(x)//n,float(method.rsplit('-',1)[1]),capture)
                    expected=original[method][protocol]['AUROC'] if replay else val['AUROC']
                    save(('slots45',arm,task,protocol,method),records,expected)
                    results[method][protocol]=val
        if gram_out is not None:
            write(dest,dict(checkpoint=s.e.sha(b/arm/'train/epoch_020.pt'),people=n,atlases=aa))
        elif not replay:write(dest,results)
        for name in methods:(out/f'{task}-{name}.scratch.npy').unlink()
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
