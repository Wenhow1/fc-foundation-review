import json,sys,os,warnings
from pathlib import Path
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score,accuracy_score,balanced_accuracy_score,roc_curve
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('once',category=ConvergenceWarning)
B=Path('/root/autodl-tmp/fc/runs/any_atlas')
def coordinates(g,tr,te):
    k=g[np.ix_(tr,tr)];v=g[np.ix_(te,tr)]
    mu=k.mean(0);avg=mu.mean()
    k=k-mu[:,None]-mu[None,:]+avg;v=v-v.mean(1)[:,None]-mu+avg
    scale=max(k.diagonal().mean(),1e-12)
    diag=(g.diagonal()[te]-2*g[np.ix_(te,tr)].mean(1)+avg)/scale
    k/=scale;v/=scale
    eig,u=np.linalg.eigh(k);ok=eig>max(1,eig[-1])*1e-12
    return k,v,diag,u[:,ok]*np.sqrt(eig[ok]),(v@u[:,ok])/np.sqrt(eig[ok])
def predict(model,args,m,y):
    k,v,diag,z,w=m
    if model=='LR':return LogisticRegression(C=args[0],max_iter=600).fit(z,y).predict_proba(w)[:,1]
    if model=='MLP':return MLPClassifier(hidden_layer_sizes=(args[0],),alpha=args[1],max_iter=120,random_state=11).fit(z,y).predict_proba(w)[:,1]
    if model=='RBF':
        kdiag=k.diagonal().copy();gamma=args[1]
        v=np.exp(-gamma*np.maximum(0,diag[:,None]+kdiag-2*v));k=np.exp(-gamma*np.maximum(0,kdiag[:,None]+kdiag-2*k))
    return expit(SVC(kernel='precomputed',C=args[0]).fit(k,y).decision_function(v))
def score(y,p,h):return dict(AUROC=roc_auc_score(y,p),ACC=accuracy_score(y,h),BA=balanced_accuracy_score(y,h))
def fit(seed,task):
    d=B/f's{seed}'/task;meta=json.loads((d/'roster.json').read_text());aa=meta['atlases'];y=np.asarray(meta['y']);n=len(y)
    folds=[np.asarray(f) for f in meta['folds']];grid={'LR':[(x,) for x in (.01,1,100)],'linearSVM':[(x,) for x in (.1,1,10)],'RBF':[(c,g) for c in (.1,1,10) for g in (.5,1)],'MLP':[(w,r) for w in (16,64) for r in (.001,.1)]}
    for method in ['raw','flat','mean','12','17','116','254','488']:
        g=np.load(d/f'gram-{method}.npy',mmap_mode='r');single=method in ('raw','flat')
        plans=[('main',[0],[0])]+([] if single else [('all',list(range(len(aa))),list(range(len(aa))))]+[('hold-'+a,[i for i in range(len(aa)) if i!=j],[j]) for j,a in enumerate(aa)])
        for protocol,blocks in [('fivefold',folds)]+([('UM1-YALE',[np.flatnonzero(np.isin(meta['sites'],['UM_1','YALE']))])] if task=='asd' else []):
            for mode,trainviews,testviews in plans:
                name=f'{method}_{protocol}_{mode}';save=d/(name+'.json')
                if save.exists():continue
                bank={}
                for te in blocks:
                    tr=np.setdiff1d(np.arange(n),te)
                    def expand(ids,vs):return np.concatenate([ids+i*n for i in vs])
                    models=['LR'] if method=='raw' else list(grid)
                    inner={m:[np.full(len(tr),np.nan) for _ in grid[m]] for m in models}
                    for l,r in StratifiedKFold(3,shuffle=True,random_state=25).split(tr,y[tr]):
                        src=expand(tr[l],trainviews);dst=expand(tr[r],trainviews);mat=coordinates(g,src,dst)
                        for m in models:
                            for i,arg in enumerate(grid[m]):
                                inner[m][i][r]=predict(m,arg,mat,y[src%n]).reshape(len(trainviews),len(r)).mean(0)
                    src=expand(tr,trainviews);dst=expand(te,testviews);mat=coordinates(g,src,dst)
                    for m in models:
                        best=int(np.argmax([roc_auc_score(y[tr],v) for v in inner[m]]))
                        fpr,tpr,threshold=roc_curve(y[tr],inner[m][best]);cut=threshold[np.argmax(tpr-fpr)]
                        preds=predict(m,grid[m][best],mat,y[src%n]).reshape(len(testviews),len(te))
                        for label,p in [('person_mean',preds.mean(0))]+[(aa[j],v) for j,v in zip(testviews,preds)]:
                            bank.setdefault((m,label),[]).append((y[te],p,p>=cut))
                result={}
                for (m,label),z in bank.items():
                    result.setdefault(m,{})[label]=score(*(np.concatenate(a) for a in zip(*z)))
                tmp=save.with_suffix('.tmp');tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(save)
    (d/'fits.done').touch()
if __name__=='__main__':fit(int(sys.argv[1]),sys.argv[2])
