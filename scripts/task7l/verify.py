"""Independently verify all nine-section fold-mean AUROCs from the private outputs."""
import json
from pathlib import Path
from sklearn.metrics import roc_auc_score
import numpy as np
D=Path(__file__).resolve().parent
for task in ('asd','ucla','adhd'):
    r=json.loads((D/(task+'.json')).read_bytes())
    d=json.loads((D/(task+'.private.json')).read_bytes())
    y,f,s=[np.asarray(d[k]) for k in ('y','fold','sites')]
    assert len(set(d['keys']))==len(y)==r['n']
    for name,v in d['pred'].items():
        p=np.array(v);scores=[]
        for k in range(5):
            weights=[];parts=[]
            for st in np.unique(s):
                test=(f==k)&(s==st);labels=y[test];w=sum(labels==0)*sum(labels==1)
                if w:parts.append(roc_auc_score(labels,p[test]));weights.append(w)
            scores.append(np.average(parts,weights=weights))
        np.testing.assert_allclose(np.mean(scores),r['auc'][name],atol=1e-12,rtol=0)
    assert len(r['auc'])==7 and len(r['paired'])==7
    print(task,len(y),'seven AUROCs verified')
