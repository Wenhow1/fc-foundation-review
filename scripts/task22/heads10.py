"""Fold-local compression comparisons on the signed public rule-b development split."""
import fcntl
import itertools
from pathlib import Path
from statistics import median
import os
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0,str(Q))

import numpy as np
from scipy.linalg import eigh
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from common116 import atlas_fc, mapping, paired_draws, task_metrics, torch
from external16.protocol import read, write
from external16.run import from_gram
from frozen_checkpoint import bind
from head1207_common import SOURCE, inputs
from head1207_fit import fit as neural_fit
from native import auc
from task22.heads22 import h
from task22.registry import MODEL, OUT
from task22.representations import source
from train14 import single_layer

PRIVATE = D/'private'/'heads10'
TASKS = ('asd','adhd','ucla')
DIMS = (8,16,32,64)
SVM = ('linear','rbf')
GAMMA = (.01,.1,1.,10.,100.)
NEURAL = tuple(itertools.product((8,16),('linear','mlp')))
OPT = tuple(itertools.product((1e-4,3e-4,1e-3),(1e-4,1e-3,1e-2)))
KINDS = ('pretrained','random')
nn = torch.nn


class SharedHead(nn.Module):
    def __init__(self,k,head):
        super().__init__()
        self.projection = nn.Linear(1024,k)
        self.head = nn.Linear(116*k,1) if head=='linear' else nn.Sequential(
            nn.Linear(116*k,16),nn.ReLU(),nn.Dropout(.2),nn.Linear(16,1))

    def forward(self,x):
        return self.head(self.projection(x.reshape(len(x),116,1024)).flatten(1))


def emit(task,state,**detail):
    path = OUT/f'{task}-heads10.json'
    previous = read(path) if path.exists() else {}
    if state!='failed':
        previous.pop('reason',None)
    write(path,dict(previous,state=state,**detail))


def audit_masks(ref,members,atlas,index,dev,build,model=None,bank=None):
    seen = set()
    covered = []
    for j,i in enumerate(members):
        row=dev[ref['keys'][i]]
        if model is None:
            support = mapping(row['key'].split('/')[0]+'/'+atlas)[1]
        else:
            cell,fc,xyz = atlas_fc(row,atlas,index,seen,None)
            w,support = mapping(cell)
            graph = build(cell,fc,xyz,torch.zeros_like(fc,dtype=torch.bool),None,False)
            with torch.inference_mode():
                h0 = model.encode([graph])[0].numpy()
            bank[j] = w@h0
        covered.append(support)
    return np.stack(covered)


def atlas_data(task,kind,atlas,roster,ref,dev,index,build,random):
    ix = np.asarray(roster['views'][atlas])
    if kind=='pretrained':
        path = SOURCE/f'dev-{task}-{atlas}.npy'
        x = np.load(path,mmap_mode='r',allow_pickle=False)
        coverage = audit_masks(ref,ix,atlas,index,dev,build)
    else:
        path = Path('/dev/shm')/'fc-task22-heads10'/f'{task}-{atlas}.npy'
        path.parent.mkdir(parents=True,exist_ok=True)
        stamp = PRIVATE/f'{task}-{atlas}-random.json'
        if path.is_file() and stamp.is_file():
            assert read(stamp)['keys']==[ref['keys'][i] for i in ix]
            x = np.load(path,mmap_mode='r',allow_pickle=False)
            coverage = audit_masks(ref,ix,atlas,index,dev,build)
        else:
            temp=path.with_suffix('.next')
            x=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=(len(ix),116,1024))
            coverage=audit_masks(ref,ix,atlas,index,dev,build,model=random,bank=x)
            x.flush()
            del x
            temp.replace(path)
            write(stamp,dict(keys=[ref['keys'][i] for i in ix],seed=11))
            x=np.load(path,mmap_mode='r',allow_pickle=False)
    assert x.shape==(len(ix),116,1024) and np.all(coverage.sum(1)>0)
    return ix,x,coverage


def shared_pca(x,coverage,train,evaluate,width):
    assert not set(train)&set(evaluate)
    dimension=x.shape[-1]
    moment=np.zeros((dimension,dimension),dtype=np.float64)
    total=np.zeros(dimension,dtype=np.float64)
    count=0
    for chunk in np.array_split(train,max(1,(len(train)+23)//24)):
        valid=x[chunk][coverage[chunk]].astype(np.float32)
        total+=valid.sum(0,dtype=np.float64)
        moment+=valid.T@valid
        count+=len(valid)
    assert count>=width and dimension>=width
    mean=(total/count).astype(np.float32)
    scatter=moment-np.outer(total,total)/count
    _,basis=eigh(scatter,subset_by_index=(dimension-width,dimension-1))
    ordered=basis[:,::-1].astype(np.float32)
    output=[]
    for ids in (train,evaluate):
        projected=(x[ids].astype(np.float32)-mean)@ordered
        projected[~coverage[ids]]=0
        assert np.isfinite(projected).all()
        output.append(projected)
    return output


def gram_from_features(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(len(a),-1)
    b=np.asarray(b,dtype=np.float64).reshape(len(b),-1)
    return a@a.T,b@a.T,np.einsum('ij,ij->i',b,b)


def kernelize(gamma,prepared):
    train,test,test_norm=prepared
    mu=train.mean(0)
    center=train-mu[:,None]-mu+mu.mean()
    cross=test-test.mean(1)[:,None]-mu+mu.mean()
    scale=center.trace()/len(center)
    assert np.isfinite(scale) and scale>0
    if gamma is None:
        return center/scale,cross/scale
    train_diag=np.diag(center)
    eval_diag=test_norm-2*test.mean(1)+mu.mean()
    dist=np.maximum(0.,train_diag[:,None]+train_diag-2*center)
    test_dist=np.maximum(0.,eval_diag[:,None]+train_diag-2*cross)
    return np.exp(-gamma*dist/scale),np.exp(-gamma*test_dist/scale)


def classify(settings,prepared,y):
    model,dim,c,gamma=settings
    if model=='pca_lr':
        u,v=prepared
        lr=LogisticRegression(C=c,class_weight='balanced',solver='newton-cholesky',max_iter=2000,tol=1e-8)
        fit=lr.fit(u,y)
        return fit.predict_proba(v)[:,1],116*dim+1
    train,test=prepared
    svm=SVC(C=c,kernel='precomputed',class_weight='balanced')
    svm.fit(train,y)
    score=expit(svm.decision_function(test))
    params=(116*dim+1) if model=='linear' else (int(svm.n_support_.sum())+1)
    return score,params


def nested_partitions(fold,ix,keys,y,outer):
    train=np.flatnonzero(fold!=outer)
    final=np.flatnonzero(fold==outer)
    folds=h.inner_partition(train,y,keys)+[(train,final)]
    pairs=[]
    for a,b in folds:
        assert not set(a)&set(b)
        la=np.searchsorted(ix,np.intersect1d(a,ix))
        lb=np.searchsorted(ix,np.intersect1d(b,ix))
        pairs.append((la,lb))
    return pairs


def linear_heads(folder,x,coverage,parts,y,site,*,smoke=False):
    if smoke:
        families=[('pca_lr',8),('linear',32),('rbf',1024)]
    else:
        families=[('pca_lr',d) for d in DIMS]+list(itertools.product(SVM,(32,1024)))
    cache={}
    for a,b in parts:
        pca=shared_pca(x,coverage,a,b,64)
        full=(x[a],x[b])
        cache[tuple(b)]={
            d:gram_from_features(*(full if d==1024 else (pca[0][...,:d],pca[1][...,:d])))
            for d in {dim for _,dim in families}
        }
    train,test=parts[-1]
    rows={}
    for method,dim in families:
        grid=list(itertools.product((1.,) if smoke else h.CS,
                                   GAMMA if method=='rbf' and not smoke else (1.,) if method=='rbf' else (None,)))
        transformed={}
        for a,b in parts:
            points=cache[tuple(b)][dim]
            transformed[tuple(b)]={
                g:from_gram(*points[:2]) if method=='pca_lr' else kernelize(g,points)
                for g in dict.fromkeys(g for _,g in grid)
            }
        inner=[]
        for c,gamma in grid:
            score=np.full(len(y),np.nan)
            for a,b in parts[:-1]:
                score[b],_=classify((method,dim,c,gamma),transformed[tuple(b)][gamma],y[a])
            keep=np.flatnonzero(np.isfinite(score))
            inner.append(float(auc(y[keep],score[keep],site[keep])))
        c,gamma=grid[int(np.argmax(inner))]
        pred,params=classify((method,dim,c,gamma),transformed[tuple(test)][gamma],y[train])
        rows[f'{method}-{dim}']=dict(p=pred.tolist(),parameters=params,
                                   selected=dict(C=c,gamma=gamma),inner_auc=inner)
    write(folder/'linear.private.json',rows)
    return rows


def shared_heads(folder,x,parts,y,site,outer,*,smoke=False):
    x=np.asarray(x,dtype=np.float32).reshape(len(x),-1)
    train,test=parts[-1]
    result={}
    for k,shape in (NEURAL[::3] if smoke else NEURAL):
        log=folder/f'shared-{k}-{shape}'
        def factory(_):
            return SharedHead(k,shape)
        trials=[]
        for lr,decay in (OPT[:1] if smoke else OPT):
            fits=[]
            for inner,(a,b) in enumerate(parts[:-1]):
                prefix=log/f'lr{lr:g}-wd{decay:g}'/f'inner{inner}'
                flags=dict(epochs=2 if smoke else 100,factory=factory,lr=lr,
                           weight_decay=decay,checkpoints=smoke)
                if smoke and not (prefix/'last.pt').is_file():
                    assert neural_fit(x,y,site,a,b,0.,110+10*outer+inner,prefix,stop_after=1,**flags) is None
                fits.append(neural_fit(x,y,site,a,b,0.,110+10*outer+inner,prefix,**flags))
                if smoke:
                    payload=torch.load(prefix/'last.pt',map_location='cpu',weights_only=False)
                    assert [entry['epoch'] for entry in payload['history']]==[1,2]
                    assert payload['optimizer']['state'] and (prefix/'best.pt').is_file()
            trials.append(dict(lr=lr,decay=decay,loss=float(np.mean([r['val_loss'] for r in fits])),
                               epochs=[r['best_epoch'] for r in fits]))
        best=min(trials,key=lambda r:r['loss'])
        epochs=int(median(best['epochs']))
        refit=neural_fit(x,y,site,train,test,0.,110+10*outer+3,log/'refit',epochs=epochs,inner=False,
                         factory=factory,lr=best['lr'],weight_decay=best['decay'])
        result[f'shared-{k}-{shape}']=dict(p=refit['predictions'],
            parameters=sum(p.numel() for p in factory(None).parameters()),selected=dict(best,refit_epochs=epochs))
    write(folder/'shared.private.json',result)
    return result


def compare_kind(task,kind,roster,ref,dev,index,build,random):
    keys,y,site,fold=(np.asarray(ref[k]) for k in ('keys','y','site','fold'))
    predictions={}
    sizes={}
    for atlas in roster['atlas_order']:
        emit(task,'reading_features',model=kind,atlas=atlas)
        ix,x,coverage=atlas_data(task,kind,atlas,roster,ref,dev,index,build,random)
        for outer in range(5):
            parts=nested_partitions(fold,ix,keys,y,outer)
            dest=PRIVATE/task/kind/atlas/f'fold{outer}'
            dest.mkdir(parents=True,exist_ok=True)
            emit(task,'fitting_linear',model=kind,atlas=atlas,fold=outer+1)
            path=dest/'linear.private.json'
            linear=read(path) if path.exists() else linear_heads(dest,x,coverage,parts,y[ix],site[ix])
            emit(task,'fitting_shared',model=kind,atlas=atlas,fold=outer+1)
            path=dest/'shared.private.json'
            shared=read(path) if path.exists() else shared_heads(dest,x,parts,y[ix],site[ix],outer)
            test=ix[parts[-1][1]]
            for variant,row in (linear|shared).items():
                p=predictions.setdefault(variant,np.full(len(y),np.nan))
                take=~np.isfinite(p[test])
                p[test[take]]=np.asarray(row['p'])[take]
                sizes.setdefault(variant,[]).append(row['parameters'])
    summary=[]
    for variant,p in predictions.items():
        assert np.isfinite(p).all()
        score=task_metrics(ref,p)
        draws=paired_draws(dict(ref,p=p),ref)[:,0]
        summary.append(dict(model=kind,variant=variant,metrics=score.tolist(),parameters=sizes[variant],
                            delta_auc=float(score[0]-task_metrics(ref,ref['p'])[0]),
                            ci95=np.quantile(draws,(.025,.975)).tolist()))
    write(PRIVATE/f'{task}-{kind}-out-of-fold.private.json',
          dict({k:ref[k] for k in ('keys','y','site','fold')},p={k:v.tolist() for k,v in predictions.items()}))
    return summary


def run(task):
    while True:
        states=[]
        for t in TASKS:
            p=OUT/f'{t}-labels-progress.json'
            states.append(read(p).get('state') if p.exists() else None)
        if all(s=='complete' for s in states): break
        emit(task,'waiting_for_section6',dependency=states)
        time.sleep(45)
    dev,index=source()
    task_people=dev[task]
    _,roster,ref,_=inputs(task)
    assert task_people.keys()==set(ref['keys'])
    _,build,_,_,_=bind(MODEL)
    torch.manual_seed(11)
    random=single_layer().eval().requires_grad_(False)
    combined=[]
    for kind in KINDS:
        local=PRIVATE/f'{task}-{kind}-aggregate.json'
        if not local.is_file():
            write(local,compare_kind(task,kind,roster,ref,task_people,index,build,random))
        combined.extend(read(local))
        emit(task,'complete' if kind=='random' else 'one_encoder_complete',n=len(ref['keys']),scores=combined)


def smoke():
    _,roster,ref,_=inputs('ucla')
    y=np.asarray(roster['y']);sites=np.asarray(roster['site'])
    # Restrict this plumbing test to one outer-training subset. No outer labels are scored.
    pool=np.flatnonzero(np.asarray(roster['fold'])!=0)
    take=np.r_[pool[y[pool]==0][:12],pool[y[pool]==1][:12]]
    a,b=take[np.r_[0:4,12:16]],take[np.r_[4:8,16:20]]
    c,d=take[np.r_[0:8,12:20]],take[np.r_[8:12,20:24]]
    x=np.load(SOURCE/'dev-ucla-Power264.npy',mmap_mode='r',allow_pickle=False)
    covered=np.any(x!=0,axis=2)
    folder=PRIVATE/'smoke'
    folder.mkdir(parents=True,exist_ok=True)
    l=linear_heads(folder,x,covered,[(a,b),(c,d)],y,sites,smoke=True)
    t=shared_heads(folder,x,[(a,b),(c,d)],y,sites,0,smoke=True)
    assert len(l)==3 and len(t)==2 and all(len(r['p'])==len(d) for r in (l|t).values())
    write(OUT/'heads10-smoke.json',dict(state='complete',checked=list(l|t),n_training_subset=len(take),
                                        max_epochs=2,outer_fold_samples_used=0))


if __name__=='__main__':
    os.umask(0o077)
    task=sys.argv[1]
    assert task in (*TASKS,'smoke')
    with (D/f'heads10-{task}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if task=='smoke':
            smoke()
        else:
            try:
                run(task)
            except Exception as exc:
                emit(task,'failed',reason=type(exc).__name__)
                raise
