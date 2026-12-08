"""Validate all fixed-seed scores and publish aggregate-only evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def load(path):
    return json.loads(path.read_text())


def run(source,null,out):
    out.mkdir(exist_ok=True,parents=True)
    timing=load(null/'timing.json')
    n=timing['count']
    assert n==(99 if timing['seconds']*199>10800 else 199)
    assert timing['seed1']==2026111401
    cohort=load(source/'cohort.json')
    fixed=['sleuth','neurosynth','frontoparietal','uniform']
    tags=fixed+[f'{i:03}' for i in range(1,n+1)]
    keys=('ListSort_AgeAdj','Dexterity_AgeAdj')
    sums={k:[] for k in keys}
    hashes=[]
    fold_rows=[]
    map_rows=[]
    for tag in tags:
        d=load(source/(tag+'.score.json'))
        if tag not in fixed:
            file=null/(tag+'.npy')
            digest=hashlib.sha256(file.read_bytes()).hexdigest()
            assert d['W_sha256']==digest
            w=np.load(file)
            assert w.shape==(360,) and np.isfinite(w).all() and min(w)>=0
            np.testing.assert_allclose(w.sum(),1)
            hashes.append(digest)
        values=[]
        for key in keys:
            m=d['metrics'][key]
            assert len(m['outer_r'])==len(m['alpha'])==50
            assert np.isfinite(m['outer_r']).all() and abs(m['r']-np.mean(m['outer_r']))<1e-14
            sums[key].append(m['r'])
            values.append(m['r'])
            for i,(r,alpha) in enumerate(zip(m['outer_r'],m['alpha'])):
                fold_rows.append([tag,key,i//5,i%5,r,alpha])
        map_rows.append([tag,'' if tag in fixed else 2026111400+int(tag),d['W_sha256'],*values])
    assert len(set(hashes))==n
    summary={'design_commit':'bb736b173cdceaafab930e2ab40e0786ee1d2887','timing':timing,'cohort':cohort,
             'independent_check':load(source/'independent_check.json'),'targets':{}}
    for key in keys:
        vals=np.array(sums[key])
        controls=vals[4:]
        ge=int((controls>=vals[0]).sum())
        summary['targets'][key]=dict(fixed=dict(zip(fixed,vals[:4])),random_ge=ge,ties=int((controls==vals[0]).sum()),
            rank=ge+1,denominator=n+1,one_sided_p=(ge+1)/(n+1),random_mean=float(controls.mean()),
            random_quantiles=np.quantile(controls,[0,.025,.5,.975,1]).tolist())
    for filename,header,records in [
        ('scores.tsv',['map','seed','W_npy_sha256',*keys],map_rows),
        ('fold_metrics.tsv',['map','target','repeat_zero_based','outer_zero_based','r','alpha'],fold_rows)]:
        with (out/filename).open('w') as f:
            writer=csv.writer(f,delimiter='\t',lineterminator='\n')
            writer.writerow(header)
            writer.writerows(records)
    (out/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary['targets'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('source','null','out'):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    run(a.source,a.null,a.out)
