"""Nested person-level early stopping on the matched development cohorts."""
import numpy as np
import torch
from sklearn.metrics import log_loss,roc_auc_score,roc_curve
from sklearn.model_selection import StratifiedKFold
from any_fits import coordinates

def train(g,y,tr,te,views,drop,epochs,early,linear_only=False):
    n=len(y)
    def expand(ids):return np.concatenate([ids+n*j for j in range(views)])
    *_,a,z=coordinates(g,expand(tr),expand(te))
    a,z=[torch.as_tensor(x,dtype=torch.float32) for x in (a,z)]
    torch.manual_seed(11)
    if linear_only:
        model=torch.nn.Sequential(torch.nn.Dropout(drop),torch.nn.Linear(a.shape[1],1))
    else:
        model=torch.nn.Sequential(torch.nn.Linear(a.shape[1],64),torch.nn.ReLU(),torch.nn.Dropout(drop),torch.nn.Linear(64,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    target=torch.tensor(np.tile(y[tr],views),dtype=torch.float32)
    trace=[];lowest=float('inf');best=None
    def predict(x):
        return model(x).flatten().sigmoid().reshape(views,-1).mean(0).detach().numpy().astype(float)
    for epoch in range(1,epochs+1):
        model.train();opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(model(a).flatten(),target).backward()
        opt.step();model.eval()
        with torch.no_grad():
            p=predict(a);row=dict(epoch=epoch,train_loss=log_loss(y[tr],p),train_AUROC=roc_auc_score(y[tr],p))
            if early:
                v=predict(z);row.update(val_loss=log_loss(y[te],v),val_AUROC=roc_auc_score(y[te],v))
                if row['val_loss']<lowest:lowest=row['val_loss'];best=(epoch,v)
        trace.append(row)
        if early and epoch-best[0]>=10:break
    if not early:best=(epochs,predict(z))
    return best[0],best[1],trace

def evaluate(g,y,blocks,views,drop,capture=None,linear_only=False):
    labels=[];scores=[];hard=[];logs=[]
    for i,out in enumerate(blocks):
        te=np.asarray(out);tr=np.setdiff1d(np.arange(len(y)),te)
        inner=np.full(len(tr),np.nan);rounds=[];records=[]
        for j,(a,b) in enumerate(StratifiedKFold(3,shuffle=True,random_state=25).split(tr,y[tr])):
            ep,p,trace=train(g,y,tr[a],tr[b],views,drop,100,True,linear_only)
            inner[b]=p;rounds.append(ep)
            records.append(dict(inner_fold=j,n_train=len(a),n_val=len(b),best_epoch=ep,trace=trace))
        fpr,tpr,cuts=roc_curve(y[tr],inner);cut=cuts[np.argmax(tpr-fpr)]
        ep,p,trace=train(g,y,tr,te,views,drop,int(np.median(rounds)),False,linear_only)
        if capture is not None: capture(i,te,p)
        labels.extend(y[te]);scores.extend(p);hard.extend(p>=cut)
        logs.append(dict(fold=i,n_train=len(tr),n_test=len(te),inner=records,threshold=float(cut),refit_epochs=ep,refit_trace=trace,outer_loss=log_loss(y[te],p)))
    y=np.array(labels);h=np.array(hard);sens=h[y==1].mean();spec=(~h[y==0]).mean()
    return dict(n=len(y),dropout=drop,seed=11,AUROC=roc_auc_score(y,scores),ACC=(y==h).mean(),BA=(sens+spec)/2,sensitivity=sens,specificity=spec,losses=logs)
