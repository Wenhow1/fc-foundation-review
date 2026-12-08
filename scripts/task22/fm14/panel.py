"""Bind Task 22 §14 to the signed H1 rosters and three existing paired references."""
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
Q = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Q))

import numpy as np
from common116 import cohorts, paired_draws, task_metrics
from external16.protocol import read, write
from head1207_common import inputs
from task22.registry import OUT

TASKS = {'asd':'AAL116','adhd':'Power264','ucla':'Power264'}
PRIVATE = Q/'task22/private/fm14'
COUNTS = {'asd':757,'adhd':277,'ucla':171}
BASE = ('C3ns-s11-half-H1','Pearson','Tangent')


def panel(task,registered):
    _,roster,ref,_ = inputs(task)
    assert len(ref['keys'])==len(set(ref['keys']))==COUNTS[task]
    rows={r['key']:r for r in registered}
    assert rows.keys()==set(ref['keys'])
    assert [rows[k]['y'] for k in ref['keys']]==ref['y']
    assert [rows[k]['fold'] for k in ref['keys']]==ref['fold']
    return roster,ref,rows


def comparators(task,ref):
    raw=read(Q/'task14-r/scores/B11'/f'{task}.private.json')
    tangent=read(Q/'tg0-lw'/f'{task}.private.json')
    for r in (raw,tangent):
        assert all(ref[key]==r[key] for key in ('keys','fold','y'))
        if 'site' in r:
            assert ref['site']==r['site']
    return dict(zip(BASE,(ref['p'],raw['p']['raw'],tangent['pred']['b']),strict=True))


def compare(task,ref,p,extra=None):
    probabilities=np.asarray(p)
    assert np.isfinite(probabilities).all()
    own=task_metrics(ref,p)
    anchors=comparators(task,ref)
    if extra:
        anchors.update(extra)
    result={}
    for label,scores in anchors.items():
        reference=task_metrics(ref,scores)
        draws=paired_draws(dict(ref,p=p),dict(ref,p=scores))
        result[label]=dict(metrics=reference.tolist(),delta=(own-reference).tolist(),
                           ci95=np.quantile(draws,(.025,.975),axis=0).T.tolist())
    return dict(n=len(p),metrics=own.tolist(),comparisons=result)


def inventory():
    dev,_,index,_=cohorts()
    result={}
    for task,target in TASKS.items():
        roster,ref,_=panel(task,dev[task])
        family_sets=[set(index[k]['atlases']) for k in ref['keys']]
        raw=comparators(task,ref)
        assert all(np.isfinite(p).all() for p in raw.values())
        result[task]=dict(n=len(family_sets),brain_gfm_atlas=target,
                          brain_gfm_available=sum(target in ats for ats in family_sets),
                          native_schaefer100=sum('Schaefer100' in ats for ats in family_sets),
                          folds=np.bincount(ref['fold'],minlength=5).tolist(),
                          controls=sorted(raw))
    write(OUT/'fm14-inventory.json',result)


if __name__=='__main__':
    os.umask(0o077)
    inventory()
