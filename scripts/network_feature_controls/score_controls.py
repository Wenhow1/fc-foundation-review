import sys
from pathlib import Path
import numpy as np
from common import FC,PRIVATE,PUBLIC,read,dump
from cohorts import digest
from metrics40 import youden,measure,weights,statcols
BASE=FC/'runs/network_feature_controls'
OLD=FC/'runs/task33_downstream'
T40=FC/'runs/task40'
T41=FC/'runs/task41'
sys.path.insert(0,str(OLD/'code'))
import classify

TASKS=classify.TASKS
SEEDS=(11,12,13)


def fold_scores(t,arm,k,te,tr,y,keys):
    if arm=='tangent':
        with np.load(T41/'private'/t/f'tangent{k}/test.npz') as z:
            assert z['keys'].tolist()==[keys[i] for i in te]
            p=z['p'][:,1]
        info=read(T41/'tuesday/reports'/f'{t}.json')['folds'][k]
        assert info['fold']==k and info['n_test']==len(te) and info['n_train']==len(tr)
        return p,p>=info['youden']
    if arm=='S2':
        dirs=[OLD/'private'/f'V4_{s}'/t for s in SEEDS]
    elif arm=='V4':
        dirs=[T40/'private/main'/t/f'V4_{s}' for s in SEEDS]
    elif arm=='raw':
        dirs=[T40/'private/main'/t/'raw']
    else:
        dirs=[BASE/'private'/arm/t]
    outer=[];inner=[]
    for d in dirs:
        with np.load(d/f'fold{k}.npz') as z:
            assert np.array_equal(te,z['te']) and np.array_equal(tr,z['tr'])
            outer.append(z['test']);inner.append(z['inner'])
    p=np.mean(outer,axis=0);inside=np.mean(inner,axis=0)
    assert np.isfinite(inside).all() and inside.shape==(len(tr),)
    return p,p>=youden(y[tr],inside)


def score(t,stage):
    rows=read(PRIVATE/f'{t}.json')
    spec=read(PUBLIC/'freeze.json')[t]
    assert digest(PRIVATE/f'{t}.json')==spec['roster_sha256']
    keys=[r['key'] for r in rows];pos={key:i for i,key in enumerate(keys)}
    y=np.array([r['y'] for r in rows]);n=len(y)
    arms=('S2','raw','tangent','V4') if stage=='ensemble' else ('V4','network','network_raw','raw')
    raw={a:np.full(n,np.nan) for a in arms}
    pred={a:np.zeros(n,dtype=bool) for a in arms}
    seen=[]
    for k in range(5):
        fold=PUBLIC/t/f'fold{k}.txt'
        assert digest(fold)==spec['files'][fold.name]
        te=np.array([pos[key] for key in fold.read_text().splitlines()])
        tr=np.setdiff1d(np.arange(n),te);seen.extend(te)
        for a in arms:
            raw[a][te],pred[a][te]=fold_scores(t,a,k,te,tr,y,keys)
    assert sorted(seen)==list(range(n))
    w=weights(n);bank={};scores=[];pairs=[]
    for a in arms:
        assert np.isfinite(raw[a]).all() and ((raw[a]>=0)&(raw[a]<=1)).all()
        bank[a],_=measure(y,raw[a],pred[a],w)
        scores.append(dict(task=t,n=n,model=a,**statcols(bank[a])))
    contrasts=[('S2',a) for a in ('raw','tangent','V4')] if stage=='ensemble' else [('V4','network'),('V4','network_raw'),('network','raw')]
    for a,b in contrasts:
        pairs.append(dict(task=t,n=n,model=a,reference=b,**statcols(bank[a]-bank[b])))
    dump(BASE/'reports'/stage/f'{t}.json',dict(scores=scores,paired=pairs))
    print(stage,t,'scored',flush=True)


def summarize(stage):
    classify.BASE=BASE
    payload=[read(BASE/'reports'/stage/f'{t}.json') for t in TASKS]
    for key in ('scores','paired'):
        classify.table(f'{stage}_{key}.tsv',[row for entry in payload for row in entry[key]])
    if stage=='network':
        tasks=[r['task'] for entry in payload for r in entry['paired'] if r['model']=='V4' and r['reference']=='network' and r['AUROC_lo']>0]
        dump(BASE/'reports/decision.json',dict(tasks=tasks,count=len(tasks),decision='编码器在网络特征之外有增益' if len(tasks)>=2 else '下游提升主要来自网络级特征'))


if __name__=='__main__':
    action=sys.argv[1]
    if action=='fit':
        classify.BASE=BASE
        classify.fit(*sys.argv[2:])
    elif action=='summarize':
        summarize(sys.argv[2])
    else:
        score(sys.argv[2],action)
