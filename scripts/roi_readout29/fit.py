"""Original nested LR and Youden threshold, with endpoint losses and individual OOF scores."""
import sys
import numpy as np
from sklearn.metrics import log_loss,roc_auc_score
from sklearn.linear_model import LogisticRegression
from statistics24 import features
from sites_full import B,c,linear,five,collect,save


def run(arm,task):
    dest=B/'stress29'/('ROI29-'+arm+'-'+task+'.json')
    if dest.exists():return
    path=B/'private'/('ROI29-'+arm)/task
    x=np.load(path/'features.npy',mmap_mode='r')
    spec,rows,folds,views=c.data(task);del views
    assert c.read(path/'features.json')['roster']==spec['roster_sha256']
    y=np.asarray([r['y'] for r in rows]);plans={'fivefold':folds}
    if task=='asd':
        m=c.read(B/'private/sites.json')['asd']
        assert [(r['key'],r['y']) for r in rows]==[(r[0],r[1]) for r in m]
        plans['original']=[np.flatnonzero([r[2]=='test' for r in m])]
    baseline=c.read(B/'reports'/('allmetrics-'+arm+'.json'))
    summary={}
    for protocol,blocks in plans.items():
        records=[];decisions=[];traces=[]
        for i,part in enumerate(blocks):
            te=np.asarray(part);tr=np.setdiff1d(np.arange(len(y)),te)
            prob,params=linear(x,y,tr,te,c.exp.nested(rows,tr),False,False)
            reg=params['regularization'];p=prob[:,1]
            inner=c.innerprob(x,rows,y,tr,reg);cut=c.youden(y[tr],inner)
            a,b=features(x,tr,te,False)
            lr=LogisticRegression(C=reg,max_iter=1000).fit(a,y[tr])
            np.testing.assert_allclose(lr.predict_proba(b)[:,1],p,atol=1e-10,rtol=0)
            train=lr.predict_proba(a)[:,1]
            trace=dict(fold=i,seed=11,C=reg,solver_iterations=int(lr.n_iter_.max()))
            for split,idx,v in [('train',tr,train),('inner_oof',tr,inner),('outer',te,p)]:
                trace[split]=dict(n=len(idx),loss=log_loss(y[idx],v),AUROC=roc_auc_score(y[idx],v))
            traces.append(trace)
            records.extend(collect(rows,i,te,p));decisions.extend(p>=cut)
        labels=np.array([r[2] for r in records])
        stats=five(labels,np.array([r[3] for r in records]),np.asarray(decisions))
        assert save(('ROI29',arm,task,protocol),records,stats['AUROC'])
        ref=baseline[task+'-'+protocol]
        summary[protocol]=dict(masked=stats,complete={k:ref[k] for k in stats},losses=traces)
    c.dump(dest,summary)
if __name__=='__main__':run(*sys.argv[1:])
