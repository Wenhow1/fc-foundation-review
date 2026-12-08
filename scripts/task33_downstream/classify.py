"""Frozen fivefold logistic probes and paired S2 classification comparisons."""
import csv
import sys
from pathlib import Path
import numpy as np
from build import FC, PRIVATE, data, exp, innerprob, save, read, dump
from metrics40 import weights, measure, youden, statcols
from statistics24 import linear

BASE=FC/'runs/task33_downstream'
TASKS=('asd','adhd','sz_cobre','sz_ucla','sz_pooled')
FAMILIES=('V4','V0','random')
SEEDS=(11,12,13)


def fit(arm,task):
    folder=BASE/'private'/arm/task
    _,rows,folds,views=data(task)
    del views
    y=np.array([r['y'] for r in rows])
    x=np.load(folder/'features.npy',mmap_mode='r')
    assert len(x)==len(y)
    for i,part in enumerate(folds):
        path=folder/f'fold{i}.npz'
        if path.exists():
            continue
        te=np.array(part)
        tr=np.setdiff1d(np.arange(len(y)),te)
        p,params=linear(x,y,tr,te,exp.nested(rows,tr),False,False)
        inn=innerprob(x,rows,y,tr,params['regularization'])
        save(folder,path.stem,te,p[:,1],tr,inn)
        print(arm,task,path.stem,flush=True)


def table(name,records):
    target=BASE/'reports'/name
    with target.with_suffix('.tmp').open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(records[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    target.with_suffix('.tmp').replace(target)


def report():
    absolute=[]
    contrasts=[]
    for task in TASKS:
        _,rows,folds,views=data(task)
        del views
        y=np.array([r['y'] for r in rows])
        w=weights(len(y))
        for rule in ('youden','fixed_0.5'):
            bank={}
            for fam in FAMILIES:
                for seed in SEEDS:
                    arm=f'{fam}_{seed}'
                    p=np.full(len(y),np.nan)
                    h=np.zeros(len(y),dtype=bool)
                    for i,part in enumerate(folds):
                        with np.load(BASE/'private'/arm/task/f'fold{i}.npz') as z:
                            tr,te=z['tr'],z['te']
                            assert np.array_equal(te,part) and np.array_equal(tr,np.setdiff1d(np.arange(len(y)),te))
                            assert np.isfinite(z['inner']).all() and np.isfinite(z['test']).all()
                            cut=youden(y[tr],z['inner']) if rule=='youden' else .5
                            p[te]=z['test']
                            h[te]=p[te]>=cut
                    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
                    bank[arm],_=measure(y,p,h,w)
                    absolute.append(dict(task=task,arm=arm,rule=rule,n=len(y),**statcols(bank[arm])))
            for comp in ('V0','random'):
                diffs=[bank[f'V4_{s}']-bank[f'{comp}_{s}'] for s in SEEDS]
                for s,delta in zip([*SEEDS,'mean'],[*diffs,np.mean(diffs,axis=0)]):
                    contrasts.append(dict(task=task,reference=comp,seed=s,rule=rule,n=len(y),**statcols(delta)))
    table('metrics.tsv',absolute)
    table('paired.tsv',contrasts)
    lines=['# 任务 33 · S2 三种子冻结分类对照', '',
           '表中为同种子配对差的三种子均值，单位为百分点。方括号为按人配对重抽 2,000 次的 95% 区间。ACC、灵敏度和特异性使用各训练折内选择的 Youden 阈值。',
           '', '|队列|真实 V4 减去|AUROC|ACC|灵敏度|特异性|', '|---|---|---:|---:|---:|---:|']
    for row in contrasts:
        if row['seed']!='mean' or row['rule']!='youden':
            continue
        cells=[f"{100*row[m]:+.2f} [{100*row[m+'_lo']:+.2f}, {100*row[m+'_hi']:+.2f}]" for m in ('AUROC','ACC','sensitivity','specificity')]
        label='无视角' if row['reference']=='V0' else '随机归属'
        lines.append('|'+ '|'.join([row['task'],label,*cells])+'|')
    lines+=['','[绝对成绩](metrics.tsv) · [各个种子、阈值及配对区间](paired.tsv)',
            '', 'SZ 合并复用两个精神分裂症分库人员，区间未做多重比较校正。部分人员以无标签形式参与过预训练。']
    (BASE/'reports/README.md').write_text('\n'.join(lines)+'\n')
    dump(BASE/'status.json',dict(state='complete',folds=225,metrics_rows=len(absolute),paired_rows=len(contrasts)))


if __name__=='__main__':
    if len(sys.argv)==1:
        report()
    else:
        fit(*sys.argv[1:])
