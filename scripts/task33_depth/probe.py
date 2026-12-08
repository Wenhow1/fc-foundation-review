"""Reuse the nine-model frozen probe one arm at a time, under an isolated output root."""
import csv
import sys
from pathlib import Path

import numpy as np
FC=Path('/root/autodl-tmp/fc')
BASE=FC/'runs/task33_depth'
PREV=FC/'runs/task33_downstream'
sys.path.insert(0,str(PREV/'code'))


def score():
    import classify as c
    rows=[]; pairs=[]
    for t in c.TASKS:
        _,people,folds,_=c.data(t)
        y=np.array([r['y'] for r in people]); w=c.weights(len(y))
        for rule in ('youden','fixed_0.5'):
            values=[]
            for root,arm in ((BASE,'deep_11'),(PREV,'V4_11')):
                p=np.full(len(y),np.nan); h=np.zeros(len(y),bool)
                for i,part in enumerate(folds):
                    with np.load(root/'private'/arm/t/f'fold{i}.npz') as z:
                        tr,te=z['tr'],z['te']
                        assert np.array_equal(te,part) and np.array_equal(tr,np.setdiff1d(np.arange(len(y)),te))
                        p[te]=z['test']; h[te]=p[te]>=(c.youden(y[tr],z['inner']) if rule=='youden' else .5)
                assert np.isfinite(p).all()
                v,_=c.measure(y,p,h,w);values.append(v)
                rows.append(dict(task=t,rule=rule,arm=arm,n=len(y),**c.statcols(v)))
            pairs.append(dict(task=t,rule=rule,n=len(y),**c.statcols(values[0]-values[1])))
    c.BASE=BASE
    c.table('probe_metrics.tsv',rows)
    c.table('probe_paired.tsv',pairs)
    c.dump(BASE/'status.json',dict(state='complete',folds=25,tasks=5))


if __name__=='__main__':
    action=sys.argv[1]
    if action=='extract':
        import extract as e
        e.BASE=BASE
        e.extract('deep_11',sys.argv[2],len(sys.argv)>3)
    elif action=='fit':
        import classify as c
        c.BASE=BASE
        c.fit('deep_11',sys.argv[2])
    else:
        score()
