import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler


def metrics(y,p,reg):
    if reg:
        r=np.corrcoef(y,p)[0,1] if np.ptp(y)>0 and np.ptp(p)>0 else np.nan
        return {"MAE":mean_absolute_error(y,p),"Pearson_r":r}
    # Each score column ranks its own class, including raw KRR scores.
    auc=np.mean([roc_auc_score(y==k,p[:,k]) for k in range(p.shape[1])])
    return {"AUROC":auc,"balanced_accuracy":balanced_accuracy_score(y,p.argmax(1))}


def objective(y,p,reg):
    if reg:
        return -mean_absolute_error(y,p)
    return metrics(y,p,False)["AUROC"]


def intervals(y,p,reg):
    point=metrics(y,p,reg)
    samples={k:[] for k in point}
    rng=np.random.default_rng(24)
    for _ in range(2000):
        ix=rng.integers(len(y),size=len(y))
        if not reg and len(np.unique(y[ix]))!=p.shape[1]:
            continue
        for key,v in metrics(y[ix],p[ix],reg).items():
            if np.isfinite(v):
                samples[key].append(v)
    return [(k,v,*(np.quantile(samples[k],[.025,.975]) if samples[k] else [None,None]),len(samples[k]))
            for k,v in point.items()]


def features(X,fit,test,kernel):
    scaler=StandardScaler().fit(X[fit])
    a=scaler.transform(X[fit]).astype(np.float64)
    b=scaler.transform(X[test]).astype(np.float64)
    # Normalize the linear kernel by feature count. Train-fold Gram
    # eigencoordinates implement the same L2 primal in at most n_train axes.
    d=a.shape[1]
    k=a@a.T/d
    cross=b@a.T/d
    if kernel:
        diag=k.diagonal()
        kt=np.exp(-np.maximum(0,diag[:,None]+diag[None,:]-2*k))
        kb=np.exp(-np.maximum(0,(b*b).sum(1)[:,None]/d+diag[None,:]-2*cross))
        return kt,kb
    eig,u=np.linalg.eigh(k)
    ok=eig>max(1,eig[-1])*1e-12
    return u[:,ok]*np.sqrt(eig[ok]), (cross@u[:,ok])/np.sqrt(eig[ok])


def linear(X,y,train,test,inner,reg,kernel):
    params=[.01,1.,100.]
    def predict(a,b,labels,h):
        if kernel:
            target=labels if reg else np.eye(int(y[train].max())+1)[labels]
            return KernelRidge(alpha=h,kernel="precomputed").fit(a,target).predict(b)
        if reg:
            return Ridge(alpha=h).fit(a,labels).predict(b)
        return LogisticRegression(C=h,max_iter=1000).fit(a,labels).predict_proba(b)
    scores=np.zeros(len(params))
    for tr,val in inner:
        a,b=features(X,tr,val,kernel)
        for i,h in enumerate(params):
            scores[i]+=objective(y[val],predict(a,b,y[tr],h),reg)
    h=params[int(scores.argmax())]
    a,b=features(X,train,test,kernel)
    return predict(a,b,y[train],h),dict(regularization=h)
