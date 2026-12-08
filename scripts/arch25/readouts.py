"""CPU head fitting on frozen, exact subject-key manifests and training-only thresholds."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,accuracy_score
import classify as c
from statistics24 import linear
B=c.FC/'runs/arch25'
def freeze():
    splits={}
    for task,sites in [('asd',['UM_1','YALE']),('adhd',['OHSU','NI']),('sz_pooled',['SZ_UCLA'])]:
        rows=c.read(c.PRIVATE/(task+'.json'))
        buckets=[[r for r in rows if r['site'] in sites and r['y']==y] for y in (0,1)]
        for v in buckets:v.sort(key=lambda r:hashlib.sha256(('arch25|11|'+r['key']).encode()).digest())
        k={'adhd':62,'sz_pooled':50}.get(task)
        selected={r['key'] for v in buckets for r in v[:k]}
        if k:assert len(selected)==2*k
        splits[task]=[[r['key'],r['y'],'test' if r['key'] in selected else 'exclude' if task=='sz_pooled' and r['site'] in sites else 'train'] for r in rows]
    out=B/'private/sites.json'
    if out.exists():assert c.read(out)==splits
    else:c.dump(out,splits)
    return splits
def metrics(arm,base,site):
    from person_scores import collect,save
    results={}
    for task in c.TASKS:
        _,rows,folds,views=c.data(task);del views
        folder=base/'private'/arm/task
        x=np.load(folder/'features.npy',mmap_mode='r')
        y=np.array([r['y'] for r in rows]);p=np.full(len(y),np.nan);h=np.zeros(len(y),bool)
        records=[]
        for i,te in enumerate(folds):
            with np.load(folder/f'fold{i}.npz') as z:
                tr=np.setdiff1d(np.arange(len(y)),te)
                assert np.array_equal(z['te'],te) and np.array_equal(z['tr'],tr)
                records.extend(collect(rows,i,te,z['test']))
                p[te]=z['test'];h[te]=p[te]>=c.youden(y[tr],z['inner'])
        results[task]=dict(AUROC=roc_auc_score(y,p),ACC=accuracy_score(y,h))
        save(('flat',arm,task,'fivefold'),records,results[task]['AUROC'])
        if task in site:
            s=site[task];assert [(r['key'],r['y']) for r in rows]==[(k,l) for k,l,_ in s]
            tr,te=[np.array([i for i,r in enumerate(s) if r[2]==v]) for v in ('train','test')]
            pred,params=linear(x,y,tr,te,c.exp.nested(rows,tr),False,False)
            cut=c.youden(y[tr],c.innerprob(x,rows,y,tr,params['regularization']))
            results[task]['site']=dict(n=len(te),AUROC=roc_auc_score(y[te],pred[:,1]),ACC=accuracy_score(y[te],pred[:,1]>=cut))
            save(('site',arm,task+'-original'),collect(rows,'site',te,pred[:,1]),results[task]['site']['AUROC'])
    c.dump(B/'reports'/(arm+'.json'),results)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='fit':
        c.BASE=B;c.fit(*sys.argv[2:])
    else:
        a=sys.argv[1];metrics(a,c.BASE if a.startswith('V4_') else B,freeze())
