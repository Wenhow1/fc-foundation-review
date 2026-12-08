import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,roc_curve,log_loss
from sklearn.model_selection import StratifiedKFold
from fit import CACHE,ARM,SIZES,CS,boundary,r

THIRD=os.environ.get('FC_SCHAEFER116')=='1'
ROOT=r.b/'tonight01/schaefer' if THIRD else r.b/'slots116'
WORK=Path('/root/fc-rebuildable-readouts')/('task3-schaefer' if THIRD else 'slots116')


@torch.inference_mode()
def aal_gram(task,rows,aa,flat):
    WORK.mkdir(parents=True,exist_ok=True)
    dest=WORK/(task+'-gram.npy')
    if dest.exists():return np.load(dest,mmap_mode='r')
    ckpath=r.b/ARM/'train/epoch_020.pt'
    info=json.loads((CACHE/(task+'.json')).read_text())
    assert info==dict(checkpoint=r.s.e.sha(ckpath),people=len(rows),atlases=aa)
    ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    assert ck['step']==82260
    cfg=ck['config'];m=r.design.Design(cfg);r.s.configure_encoder(m.encoder,qk_norm=True)
    m.load_state_dict(ck['model']);m.encoder.decoder=r.SelfPairReadout();m.eval()
    scratch=WORK/(task+'-features.npy')
    x=np.lib.format.open_memmap(scratch,mode='w+',dtype='float32',shape=(len(aa)*len(rows),116*1024+116))
    weights={}
    for i,person in enumerate(rows):
        for j,(atlas,(fc,xyz,cell)) in enumerate(r.study.views(person,aa).items()):
            assert aa[j]==atlas
            if cell not in weights:
                w=np.load(ROOT/'matrices'/(cell.replace('/','__')+'.npy'))
                den=w.sum(0); weights[cell]=(torch.from_numpy((w/np.where(den>0,den,1)).T.astype('float32')),torch.tensor(den==0))
            w,empty=weights[cell]
            if j==0:h=torch.tensor(flat[i].reshape(len(fc),1024))
            else:
                g=r.design.graph(cfg,cell,fc,torch.zeros_like(fc,dtype=torch.bool),xyz)
                h=m(g,torch.arange(len(fc)).expand(2,-1)).reshape(len(fc),1024)
            a=w@h
            assert torch.isfinite(a).all() and not a[empty].count_nonzero()
            if not THIRD and cell=='ABIDE-I/AAL116':assert torch.equal(a,h)
            x[i+j*len(rows)]=torch.cat((a.flatten(),empty.float())).numpy()
    g=np.zeros((len(x),len(x)))
    for col in range(0,x.shape[1],256):
        block=x[:,col:col+256].astype(float)
        g+=block@block.T
    tmp=dest.with_suffix('.new.npy');np.save(tmp,g);tmp.replace(dest)
    del x;scratch.unlink()
    return g


def fits(g,y,tr,te,train_views,test_views,cs):
    n=len(y)
    src=np.concatenate([tr+j*n for j in train_views])
    dst=np.concatenate([te+j*n for j in test_views])
    _,_,_,a,b=r.coordinates(g,src,dst)
    result={}
    for C in cs:
        model=LogisticRegression(C=C,max_iter=600).fit(a,y[src%n])
        p=model.predict_proba(b)[:,1].reshape(len(test_views),-1)
        train=model.predict_proba(a)[:,1].reshape(len(train_views),-1).mean(0)
        result[C]=(p,train,int(model.n_iter_.max()))
    return result


def score(task,view,mode,protocol,i,te,rows,y,aa,g,train_views,test_views):
    folder=ROOT/'private'/task/view/mode/protocol;folder.mkdir(exist_ok=True,parents=True)
    dest=folder/f'fold{i}.json'
    if dest.exists():return
    tr=np.setdiff1d(np.arange(len(y)),te)
    bank={C:np.full(len(tr),np.nan) for C in CS}
    iters={C:[] for C in CS}
    for ti,vi in StratifiedKFold(3,shuffle=True,random_state=25).split(tr,y[tr]):
        res=fits(g,y,tr[ti],tr[vi],train_views,train_views,CS)
        for C,(p,_,n_iter) in res.items():
            bank[C][vi]=p.mean(0);iters[C].append(n_iter)
    C=max(CS,key=lambda c:roc_auc_score(y[tr],bank[c]))
    inner=bank[C];fp,tp,tau=roc_curve(y[tr],inner);cut=tau[np.argmax(tp-fp)]
    preds,train,it=fits(g,y,tr,te,train_views,test_views,[C])[C]
    p=preds.mean(0);hard=p>=cut;target=y[te]
    auc=roc_auc_score(target,p);ta=roc_auc_score(y[tr],train)
    if view=='45' and mode=='all':
        old=json.loads((r.b/'cgrid30/private'/task/'slots/LR'/protocol/f'fold{i}.json').read_text())
        assert old['person']==[rows[j]['key'] for j in te] and C==old['results']['LR9']['C']
        np.testing.assert_array_equal(p,old['results']['LR9']['prob'])
    rec=dict(fold=i,seed=11,task=task,protocol=protocol,view=view,mode=mode,atlases=aa,
             train_atlases=[aa[j] for j in train_views],test_atlases=[aa[j] for j in test_views],
             person=[rows[j]['key'] for j in te],y=target.tolist(),prob=p.tolist(),
             by_atlas_prob={aa[j]:col.tolist() for j,col in zip(test_views,preds)},
             per_atlas={aa[j]:roc_auc_score(target,col) for j,col in zip(test_views,preds)},
             threshold=float(cut) if np.isfinite(cut) else 'infinity',C=C,position=boundary(C,CS),
             n_train=len(tr),n_test=len(te),train_loss=log_loss(y[tr],train),inner_loss=log_loss(y[tr],inner),
             outer_loss=log_loss(target,p),inner_AUC=roc_auc_score(y[tr],inner),iterations=it,inner_iterations=iters[C],
             AUC=auc,ACC=np.mean(hard==target),SEN=np.mean(hard[target==1]),SPE=np.mean(~hard[target==0]),
             train_AUC=ta,gap=ta-auc)
    r.write(dest,rec)


def run(task):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    rows,folds=r.study.cohort(task);aa=r.study.atlases(task);n=len(rows)
    assert n==len({p['key'] for p in rows})==SIZES[task]
    assert len(folds)==5 and sorted(np.concatenate(folds).tolist())==list(range(n))
    y=np.array([p['y'] for p in rows])
    plans={'fivefold':folds}
    if task=='asd':
        te=np.flatnonzero([p['site'] in ('UM_1','YALE') for p in rows]);assert len(te)==156
        plans['UM1-YALE']=[te]
    atlas=list(range(len(aa)))
    modes=[('all',atlas,atlas),('primary',[0],[0])]
    if task in ('asd','sz_pooled'):
        modes += [('leave-'+aa[j],[v for v in atlas if v!=j],[j]) for j in atlas]
    for view in (('Schaefer100+TianS1',) if THIRD else ('45','116')):
        if view=='45':
            # heads29's Gram is derived from the retained R4 slot vectors.
            g=np.load(r.b/'heads29/cache'/ARM/(task+'-slots-gram.npy'),mmap_mode='r')
        else:g=aal_gram(task,rows,aa,np.load(CACHE/(task+'-flat.npy'),mmap_mode='r'))
        assert g.shape==(n*len(aa),)*2
        for mode,trv,tev in modes:
            for protocol,blocks in plans.items():
                for i,te in enumerate(blocks): score(task,view,mode,protocol,i,np.asarray(te),rows,y,aa,g,trv,tev)
            print(task,view,mode,flush=True)

if __name__=='__main__':
    os.umask(0o077);run(sys.argv[1])
