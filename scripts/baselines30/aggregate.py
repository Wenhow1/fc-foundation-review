"""Export aggregate metrics from complete, verified prediction sets only."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

base=Path('/root/autodl-tmp/fc/runs/task3_baselines30')


def summarize(method, task, splits):
    folds=[]
    keys=[]
    labels=[]
    predictions=[]
    for split in splits:
        folder=base/'private'/task/method
        receipt=json.loads((folder/(split+'.json')).read_text())
        p=folder/(split+'.npz')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['sha256']
        with np.load(p,allow_pickle=False) as z:
            y,pr=z['y'],z['p']
            h=pr>=receipt['threshold']
            values=[roc_auc_score(y,pr),np.mean(y==h),np.mean(h[y==1]),np.mean(~h[y==0])]
            np.testing.assert_allclose(values,[receipt['test']['auc'],receipt['acc'],receipt['sen'],receipt['spe']],rtol=0,atol=1e-13)
            folds.append(values)
            keys.extend(z['keys'].tolist())
            labels.extend(y.tolist())
            predictions.extend(pr.tolist())
    assert len(set(keys))==len(keys)
    row=dict(method=method,task=task,evaluation='site' if splits==['site'] else 'fivefold',n=len(keys),
             pooled_auc=roc_auc_score(labels,predictions))
    for i,k in enumerate(['auc','acc','sen','spe']):
        a=np.asarray(folds)[:,i]
        row[k]=a.mean()
        row[k+'_sd']=a.std(ddof=1) if len(a)>1 else ''
    return row


if __name__=='__main__':
    import sys
    rows=[]
    for m in sys.argv[1:]:
        for t in ['asd','adhd','sz_cobre','sz_ucla','sz_pooled']:
            rows.append(summarize(m,t,['0','1','2','3','4']))
        rows.append(summarize(m,'asd',['site']))
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
