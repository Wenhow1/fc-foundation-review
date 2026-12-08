"""Nested evaluation of independently compressed public regions. Inputs and scores stay on host."""
import json, os
from pathlib import Path
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score,roc_curve,log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from fit import r,CS,CACHE,ARM,SIZES
from any_fits import coordinates

B=r.b
D=B/'task5'
TARGETS={'128':D/'128','228':D/'228','45':B/'slots116/full45','AAL116':B/'slots116/matrices','Sch116':B/'tonight01/schaefer/matrices'}


@torch.inference_mode()
def nodes(task,rows,aa):
    path=B/ARM/'train/epoch_020.pt'
    cfginfo=json.loads((CACHE/(task+'.json')).read_text())
    assert cfginfo==dict(checkpoint=r.s.e.sha(path),people=len(rows),atlases=aa)
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['step']==82260
    cfg=ck['config'];m=r.design.Design(cfg);r.s.configure_encoder(m.encoder,qk_norm=True)
    m.load_state_dict(ck['model']);m.encoder.decoder=r.SelfPairReadout();m.eval()
    flat=np.load(CACHE/(task+'-flat.npy'),mmap_mode='r')
    bank=[[] for _ in aa]
    for i,row in enumerate(rows):
        for j,(atlas,(fc,xyz,cell)) in enumerate(r.study.views(row,aa).items()):
            assert atlas==aa[j]
            if j==0:h=flat[i].reshape(len(fc),1024)
            else:
                g=r.design.graph(cfg,cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
                h=m(g,torch.arange(len(fc)).expand(2,-1)).reshape(len(fc),1024).numpy()
            bank[j].append((cell,h))
    return bank


def pooled(bank,target):
    mats={}
    x=[];flags=[]
    for atlas in bank:
        for cell,h in atlas:
            if cell not in mats:
                w=np.load(TARGETS[target]/(cell.replace('/','__')+'.npy'))
                den=w.sum(0);mats[cell]=((w/np.where(den,den,1)).T.astype('float32'),den==0)
            w,empty=mats[cell]
            x.append(w@h);flags.append(empty)
    return np.stack(x),np.stack(flags)


def probabilities(g,y,ids,ntrain):
    *_,a,b=coordinates(g,np.arange(ntrain),np.arange(ntrain,len(ids)))
    out={}
    for c in CS:
        m=LogisticRegression(C=c,max_iter=600).fit(a,y[ids[:ntrain]%len(y)])
        out[c]=[m.predict_proba(v)[:,1] for v in (a,b)]
    return out


def fits(x,flags,y,left,right,trv,tev,dims):
    n=len(y)
    train=np.concatenate([left+i*n for i in trv])
    test=np.concatenate([right+i*n for i in tev])
    ids=np.r_[train,test];nt=len(train)
    empty=flags[ids].astype('float64')
    grams={k:empty@empty.T for k in dims}
    for region in range(x.shape[1]):
        a=x[ids,region];keep=~flags[train,region]
        if 1024 in dims:
            z=a.astype('float64');grams[1024]+=z@z.T
        if keep.sum()<2:continue
        k=min(128,int(keep.sum())-1)
        # Fewer supported training observations constrain attainable rank.
        # Missing regions stay zero after projection; the last features encode emptiness.
        p=PCA(n_components=k,svd_solver='randomized',random_state=11).fit(a[:nt][keep])
        z=p.transform(a).astype('float64');z[empty[:,region].astype(bool)]=0
        for d in (64,128):
            zz=z[:,:min(k,d)]
            grams[d]+=zz@zz.T
    result={}
    for d,g in grams.items():
        result[d]={c:(a.reshape(len(trv),-1).mean(0),b.reshape(len(tev),-1)) for c,(a,b) in probabilities(g,y,ids,nt).items()}
    return result


def run(task):
    receipt=json.loads((D/'a0/passed.json').read_text())
    assert receipt['cells']==26 and 3<=len(receipt['selected'])<=4
    for key,path in receipt['selected'].items():TARGETS[key]=D/'a0'/path
    rows,folds=r.study.cohort(task);aa=r.study.atlases(task)
    assert len(rows)==SIZES[task] and sorted(np.concatenate(folds))==list(range(len(rows)))
    bank=nodes(task,rows,aa);y=np.array([r0['y'] for r0 in rows])
    plans={'fivefold':folds}
    if task=='asd':
        site=np.flatnonzero([v['site'] in ('UM_1','YALE') for v in rows]);assert len(site)==156
        plans['UM1-YALE']=[site]
    allv=list(range(len(aa)))
    modes=[('all',allv,allv),('primary',[0],[0])]
    if task in ('asd','sz_pooled'):
        modes += [('leave-'+aa[j],[i for i in allv if i!=j],[j]) for j in allv]
    for target in TARGETS:
        x,empty=pooled(bank,target)
        dims=(64,128,1024) if target in ('128','228') or target.startswith('A0-') else (64,128)
        for mode,trv,tev in modes:
            for protocol,folds1 in plans.items():
                for i,te in enumerate(folds1):
                    folder=D/'private'/task/target/mode/protocol
                    folder.mkdir(parents=True,exist_ok=True);p=folder/f'fold{i}.json'
                    if p.exists():continue
                    te=np.asarray(te);tr=np.setdiff1d(np.arange(len(y)),te)
                    pred={d:{c:np.full(len(tr),np.nan) for c in CS} for d in dims}
                    for ti,vi in StratifiedKFold(3,shuffle=True,random_state=25).split(tr,y[tr]):
                        res=fits(x,empty,y,tr[ti],tr[vi],trv,trv,dims)
                        for d in dims:
                            for c in CS:pred[d][c][vi]=res[d][c][1].mean(0)
                    final=fits(x,empty,y,tr,te,trv,tev,dims)
                    record={}
                    for d in dims:
                        c=max(CS,key=lambda c:roc_auc_score(y[tr],pred[d][c]))
                        inner=pred[d][c];fp,tp,tau=roc_curve(y[tr],inner);cut=tau[np.argmax(tp-fp)]
                        train,test=final[d][c];score=test.mean(0);h=score>=cut;yy=y[te]
                        record[d]=dict(C=c,threshold=float(cut) if np.isfinite(cut) else 'inf',prob=score.tolist(),
                          AUC=roc_auc_score(yy,score),ACC=float(np.mean(h==yy)),SEN=float(h[yy==1].mean()),SPE=float((~h[yy==0]).mean()),
                          train_auc=roc_auc_score(y[tr],train),train_loss=log_loss(y[tr],train),inner_loss=log_loss(y[tr],inner),outer_loss=log_loss(yy,score))
                    r.write(p,dict(task=task,mode=mode,fold=i,protocol=protocol,target=target,people=[rows[j]['key'] for j in te],y=y[te].tolist(),scores=record,seed=11))
                    print(task,target,mode,protocol,i,flush=True)
        del x,empty


if __name__=='__main__':
    import sys
    os.umask(0o077);torch.set_num_threads(1);run(sys.argv[1])
