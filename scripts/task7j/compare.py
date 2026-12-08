"""Aggregate per-subject paired comparisons on common folds, stratified by site and label."""
import json,time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
sha='51454f89dc19351180c03b540a9f6ddc531830f798aca37345db00a9560458db'
base=D/'native-results'/sha
for task in ('ucla','adhd','asd'):
    files=[base/m/(task+'-'+k+'.private.json') for m,k in [('trained','native'),('random','native'),('trained','raw')]]
    while not all(p.exists() for p in files):time.sleep(10)
    data=[json.loads(p.read_bytes()) for p in files]
    for key in ('y','fold','keys','sites'):assert all(x[key]==data[0][key] for x in data)
    y,fold,site=[np.array(data[0][key]) for key in ('y','fold','sites')]
    p=np.array([x['p'] for x in data]);rng=np.random.default_rng(11);aucs=np.zeros((3,2001))
    for k in range(5):
        result=np.zeros_like(aucs);pairs=0
        for s in np.unique(site):
            neg=np.flatnonzero((fold==k)&(site==s)&(y==0));pos=np.flatnonzero((fold==k)&(site==s)&(y==1))
            if not len(neg)*len(pos):continue
            sample=np.vstack([np.r_[neg,pos],np.c_[rng.choice(neg,(2000,len(neg))),rng.choice(pos,(2000,len(pos)))]])
            pairs+=len(neg)*len(pos)
            for i,prob in enumerate(p):result[i]+=rankdata(prob[sample],axis=1)[:,len(neg):].sum(1)-len(pos)*(len(pos)+1)/2
        aucs+=result/(5*pairs)
    diff={}
    for name,a,b in [('B11-random',0,1),('random-raw',1,2),('B11-raw',0,2)]:
        v=aucs[a]-aucs[b];diff[name]=[v[0],*np.quantile(v[1:],[.025,.975])]
    dest=D/('J1-'+task+'.json');tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(n=len(y),models=['B11','random11','raw'],auc=aucs[:,0].tolist(),paired=diff)));tmp.replace(dest)
