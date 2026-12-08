"""Frozen encoder, two versions of site readouts with identical training-side selection."""
import json, hashlib, os
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,accuracy_score
from readouts import c,B,linear
from person_scores import save,collect
def five(y,p,h):
    return dict(AUROC=roc_auc_score(y,p),ACC=accuracy_score(y,h),BA=balanced_accuracy_score(y,h),
                sensitivity=float(h[y==1].mean()),specificity=float(1-h[y==0].mean()))

def run(arms=None):
    old=B/'private/sites.json'
    assert hashlib.sha256(old.read_bytes()).hexdigest()=='7725225fa856ca207186ec2802cbd8a618421fa94ed0b059ade670f31ddf57a4'
    manifests={}
    for task,target,site,n in [('asd','original','',160),('adhd','original','',124),('adhd','all','',127),('sz_pooled','original','',100),('sz_pooled','cobre_to_ucla','SZ_UCLA',171),('sz_pooled','ucla_to_cobre','COBRE',127)]:
        rows=c.read(c.PRIVATE/(task+'.json'))
        if target=='original':m=c.read(old)[task]
        else:
            sites={'OHSU','NI'} if task=='adhd' else {site}
            m=[[r['key'],r['y'],'test' if r['site'] in sites else 'train'] for r in rows]
        assert sum(x[2]=='test' for x in m)==n
        manifests[task+'-'+target]=m
    p=B/'private/sites_all_v1.json'
    if p.exists():assert c.read(p)==manifests
    else:c.dump(p,manifests)
    for a in arms or [f'V4_{s}' for s in (11,12,13)]+[f'E{i}' for i in range(1,11)]:
        dest=B/'reports'/('allmetrics-'+a+'.json')
        if dest.exists() or not (B/'reports'/(a+'.json')).exists():continue
        res={};base=c.BASE if a.startswith('V4') else B
        for key,m in manifests.items():
            task=key.split('-')[0];rows=c.read(c.PRIVATE/(task+'.json'))
            assert [(r['key'],r['y']) for r in rows]==[(x[0],x[1]) for x in m]
            x=np.load(base/'private'/a/task/'features.npy',mmap_mode='r')
            y=np.asarray([r['y'] for r in rows]);tr,te=[np.array([i for i,r in enumerate(m) if r[2]==v]) for v in ('train','test')]
            pred,pr=linear(x,y,tr,te,c.exp.nested(rows,tr),False,False)
            cut=c.youden(y[tr],c.innerprob(x,rows,y,tr,pr['regularization']))
            cls=pred[:,1]>=cut
            res[key]=dict(train=len(tr),n=len(te),**five(y[te],pred[:,1],cls))
            save(('site',a,key),collect(rows,'site',te,pred[:,1]),res[key]['AUROC'])
            if key.endswith('-original'):
                ref=c.read(B/'reports'/(a+'.json'))[task]['site']
                for k in ('AUROC','ACC'):np.testing.assert_allclose(res[key][k],ref[k],rtol=0,atol=1e-8)
        for task in c.TASKS:
            rows=c.read(c.PRIVATE/(task+'.json'));y=np.array([r['y'] for r in rows])
            p=np.full(len(y),np.nan);h=np.zeros(len(y),bool);seen=np.zeros(len(y),int)
            for i in range(5):
                with np.load(base/'private'/a/task/f'fold{i}.npz') as z:
                    tr,te=z['tr'],z['te']
                    np.testing.assert_array_equal(tr,np.setdiff1d(np.arange(len(y)),te))
                    p[te]=z['test'];h[te]=p[te]>=c.youden(y[tr],z['inner']);seen[te]+=1
            assert (seen==1).all() and np.isfinite(p).all()
            res[task+'-fivefold']=five(y,p,h)
        c.dump(dest,res)
        if a=='E10':
            c.dump(B/'reports/sitefull-E10.json',res)  # original background loop's completion receipt
if __name__=='__main__':
    import sys
    run(sys.argv[1:])
