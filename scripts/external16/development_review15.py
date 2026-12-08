"""Recompute M1 from the recorded outer-fold probabilities without fitting."""
from pathlib import Path

import numpy as np

from aggregate import accepted
from protocol import METRICS, read

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    'B': ('B11', 'B12', 'B13'),
    'C2 去 SimSiam': ('C2', 'C2-s12', 'C2-s13', 'C2-s14'),
    'C2 不含偏离种子 s13': ('C2', 'C2-s12', 'C2-s14'),
    'C3 一层': ('C3', 'C3-s12', 'C3-s13'),
    'C3-half': tuple(f'C3-s{s}-half' for s in (11, 12, 13)),
    'C3ns-half': tuple(f'C3ns-s{s}-half' for s in (11, 12, 13, 14)),
    '原始 Pearson + LR': ('Pearson',),
    '切空间（折内参考点）+ LR': ('Tangent',),
}
TASKS = {'asd': 757, 'adhd': 277, 'ucla': 171}


def task_metrics(reference, probabilities):
    y, fold, site = (np.asarray(reference[key]) for key in ('y', 'fold', 'site'))
    p = np.asarray(probabilities)
    assert p.shape == y.shape and np.isfinite(p).all()
    values = []
    for k in range(5):
        test = fold == k
        correct = (p[test] >= .5) == y[test]
        positives = y[test] == 1
        sensitivity, specificity = correct[positives].mean(), correct[~positives].mean()
        # Match M1: site-specific AUC, weighted by the number of case-control pairs.
        u, denom = 0., 0
        for s in np.unique(site[test]):
            cell = test & (site == s)
            labels = y[cell] == 1
            a, b = labels.sum(), (~labels).sum()
            _, ranks, counts = np.unique(p[cell], return_inverse=True, return_counts=True)
            midranks = counts.cumsum() - (counts - 1) / 2
            u += midranks[ranks[labels]].sum() - a * (a + 1) / 2
            denom += a * b
        assert denom > 0
        values.append((u / denom, correct.mean(), (sensitivity + specificity) / 2,
                       sensitivity, specificity))
    return np.mean(values, axis=0)


def snapshot(cutoff):
    out = dict(groups=GROUPS, tasks=TASKS, metrics=METRICS, runs={}, means={})
    tags = tuple(dict.fromkeys(t for group in GROUPS.values() for t in group))
    for task, n in TASKS.items():
        name = task + '.private.json'
        ref = read(ROOT / 'eval/B11' / name)
        assert len(ref['keys']) == len(set(ref['keys'])) == n
        assert set(ref['fold']) == set(range(5))
        scores = {}
        for tag in tags:
            if tag == 'Pearson':
                folder = ROOT / 'task14-r/scores/B11'
                value = 'raw'
            elif tag == 'Tangent':
                folder = ROOT / 'tg0-lw'
                value = 'b'
            else:
                folder = ROOT / 'eval' / tag
                value = None
            raw, result = folder / name, folder / (task + '.json')
            if not (accepted(raw, cutoff) and accepted(result, cutoff)):
                continue
            row = read(raw)
            assert all(row[k] == ref[k] for k in ('keys', 'fold', 'y'))
            assert 'site' not in row or row['site'] == ref['site']
            score = read(result)
            if tag == 'Pearson':
                p = row['p'][value]
                score = score['scores']['Pearson']
            elif tag == 'Tangent':
                p = row['pred'][value]
                score = score['metrics'][value]
            else:
                p = row['p']
            metrics = task_metrics(ref, p)
            np.testing.assert_allclose(metrics[:2], [score['auc'], score['acc']], atol=1e-12, rtol=0,
                                       err_msg=f'{tag} {task} does not match the published protocol')
            if 'ba' in score:
                np.testing.assert_allclose(metrics[2], score['ba'], atol=1e-12, rtol=0)
            scores[tag] = metrics
            out['runs'].setdefault(tag, {})[task] = metrics.tolist()
        for label, members in GROUPS.items():
            observed = np.array([scores[t] for t in members if t in scores])
            if not len(observed):
                continue
            out['means'].setdefault(label, {})[task] = dict(
                k=len(observed), registered=len(members), mean=observed.mean(0).tolist(),
                sd=observed.std(0, ddof=1).tolist() if len(observed) > 1 else None)
    return out
