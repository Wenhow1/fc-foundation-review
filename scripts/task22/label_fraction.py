"""Task 22 §6: matched label subsampling on the signed development folds."""
import fcntl
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
D = Path(__file__).resolve().parent
Q = D.parent
sys.path.insert(0, str(Q))

import numpy as np
from sklearn.covariance import LedoitWolf
from common116 import atlas_fc, paired_draws, task_metrics
from external16.protocol import read, write
from external16.run import dev_scan, from_gram
from head1207_common import inputs
from tg0 import reference, tangent
from task22.heads22 import nested, transformed
from task22.registry import MODEL, OUT
from task22.representations import PRIVATE, TASKS, source

FRACTIONS = (.10, .25, .50, 1.)
METHODS = (MODEL, 'random', 'pearson', 'tangent')
BASES = ('random', 'pearson')


def report(task, state, **fields):
    write(OUT/f'{task}-labels-progress.json', dict(task=task,state=state,**fields))


def tangent_panel(task, atlas, roster, dev, index):
    path = PRIVATE/f'{task}-{atlas}-lw.npz'
    if path.is_file():
        with np.load(path, allow_pickle=False) as bank:
            return bank['ix'], bank['cov']
    ids, covariance = [], []
    seen = set()
    for j in roster['views'][atlas]:
        row = dev[roster['keys'][j]]
        _, fc, _ = atlas_fc(row, atlas, index, seen, None)
        ts = dev_scan(row, atlas, fc.numpy())
        if ts is not None:
            ids.append(j)
            covariance.append(LedoitWolf().fit(ts).covariance_)
    ix = np.asarray(ids, dtype=np.int64)
    cov = np.asarray(covariance)
    with path.with_suffix('.partial').open('wb') as temp:
        np.savez(temp, ix=ix, cov=cov)
    path.with_suffix('.partial').replace(path)
    return ix, cov


def sampling(y, fold, fraction, replicate):
    plans = []
    for k in range(5):
        train = np.flatnonzero(fold != k)
        if fraction < 1.:
            rng = np.random.default_rng(1100+k*5+replicate)
            strata = [train[y[train] == label] for label in (0, 1)]
            train = np.sort(np.concatenate([rng.choice(v,int(np.floor(len(v)*fraction)),replace=False)
                                            for v in strata]))
        plans.append((train, np.flatnonzero(fold == k)))
    return plans


def latent_covariances(task, roster):
    dev, index = source()
    panels = {a:tangent_panel(task,a,roster,dev[task],index) for a in roster['atlas_order']}
    participants = np.unique(np.concatenate([v[0] for v in panels.values()]))
    if len(participants) != len(roster['keys']):
        raise ValueError(f'{task}: historical ROI availability covers {len(participants)} of {len(roster["keys"])}')
    return panels


def replay(ref, roster, plans, grams, panels, progress):
    keys, y, site = (np.asarray(ref[k]) for k in ('keys', 'y', 'site'))
    p = {m:np.full(len(y),np.nan) for m in METHODS}
    selected = []
    for k, (train, test) in enumerate(plans,1):
        for atlas in roster['atlas_order']:
            progress(fold=k,atlas=atlas)
            ix, cov = panels[atlas]
            for name in METHODS:
                available = np.isin(np.arange(len(y)), ix if name=='tangent' else roster['views'][atlas])
                def features(a,b):
                    if name != 'tangent':
                        label = f'{name}/output' if name in METHODS[:2] else name
                        return transformed(grams[atlas][label],a,b)
                    ia, ib = np.searchsorted(ix,a), np.searchsorted(ix,b)
                    assert np.array_equal(ix[ia],a) and np.array_equal(ix[ib],b)
                    # Fit the reference on exactly the inner or outer fitting rows.
                    v = tangent(cov[np.r_[ia,ib]],reference(cov[ia]))
                    x,z = v[:len(ia)],v[len(ia):]
                    return from_gram(x@x.T,z@x.T)
                ids,proba,C = nested(train,test,keys,y,site,available,features)
                use = ~np.isfinite(p[name][ids])
                p[name][ids[use]] = proba[use]
                selected.append(dict(fold=k,atlas=atlas,method=name,C=C))
    assert all(np.isfinite(v).all() for v in p.values())
    full = [dict(train=keys[a].tolist(),test=keys[b].tolist()) for a,b in plans]
    return dict(p={k:v.tolist() for k,v in p.items()},fitting=selected,plans=full)


def summarize(ref, runs, fraction):
    scores = {m:np.stack([task_metrics(ref,r['p'][m])[:2] for r in runs]) for m in METHODS}
    estimates = {}
    for base in BASES:
        draws = [paired_draws(dict(ref,p=r['p'][MODEL]),dict(ref,p=r['p'][base]))[:, :2] for r in runs]
        # Identical bootstrap seed preserves the same held-out draw across repeats.
        estimates[base] = dict(
            delta=(scores[MODEL]-scores[base]).mean(0).tolist(),
            ci95=np.quantile(np.mean(draws, axis=0),(.025,.975),axis=0).T.tolist())
    values = {model:dict(mean=x.mean(0).tolist(),minimum=x.min(0).tolist(),
                        maximum=x.max(0).tolist(),replicates=x.tolist()) for model,x in scores.items()}
    return dict(fraction=fraction,repeats=len(runs),metrics=values,paired=estimates)


def run(task):
    while True:
        progress = read(OUT/'split-progress.json')
        if progress.get('state') == 'complete':
            break
        if progress.get('state') == 'failed':
            raise RuntimeError('representation extraction failed')
        report(task, 'waiting_for_split')
        time.sleep(30)
    _,roster,ref,_ = inputs(task)
    y,fold = (np.asarray(ref[k]) for k in ('y','fold'))
    report(task,'binding_tangent')
    panels = latent_covariances(task,roster)
    grams = {}
    for atlas in roster['atlas_order']:
        with np.load(PRIVATE/f'{task}-{atlas}.npz',allow_pickle=False) as source_banks:
            grams[atlas] = {k:source_banks[k] for k in (f'{MODEL}/output','random/output','pearson')}

    summaries = []
    # 100% uses a single deterministic fit on the same division five times.
    for fraction in FRACTIONS:
        runs = []
        for replicate in range(5):
            marker = PRIVATE/f'{task}-{fraction:.2f}-rep{0 if fraction==1. else replicate}.private.json'
            if not marker.is_file():
                def progress(**detail):
                    report(task,'fitting',fraction=fraction,replicate=replicate+1,**detail)
                plans = sampling(y,fold,fraction,replicate)
                result = replay(ref,roster,plans,grams,panels,progress)
                if fraction == 1.:
                    np.testing.assert_allclose(result['p'][MODEL],ref['p'],rtol=0,atol=1e-8)
                write(marker,result)
            runs.append(read(marker))
        summaries.append(summarize(ref,runs,fraction))
        write(OUT/f'{task}-labels.json', dict(state='complete' if len(summaries)==4 else 'in_progress',
                                              n=len(y),n_by_tangent_atlas={a:len(p[0]) for a,p in panels.items()},
                                              summaries=summaries))
    report(task,'complete')


if __name__ == '__main__':
    task = sys.argv[1]
    assert task in TASKS
    os.umask(0o077)
    with (D/f'{task}-labels.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(task)
        except Exception as exc:
            report(task,'failed',reason=type(exc).__name__)
            raise
