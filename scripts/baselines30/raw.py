"""Same-fold raw FC baselines. All outputs except aggregate metrics stay on AutoDL."""
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.svm import SVC
from build import exp
from common import FC, read
from cohorts import digest
from metrics40 import youden
from preflight import data
from statistics24 import features

ROOT = FC / 'runs/task3_baselines30'
ARCH = FC / 'runs/arch25'
GRID = (.01, 1., 100.)


def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2))
    tmp.replace(path)


def evaluate(y, p):
    return dict(n=len(y), auc=float(roc_auc_score(y, p)), loss=float(log_loss(y, p, labels=[0, 1])))


def fit_fold(x, y, rows, tr, te, learner):
    parts = list(exp.nested(rows, tr))
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in parts])), np.sort(tr))
    scores = np.zeros(len(GRID))
    inner = np.full((len(GRID), len(y)), np.nan)

    def fit(a, labels, c):
        if learner == 'lr':
            return LogisticRegression(C=c, max_iter=1000).fit(a, labels)
        return SVC(kernel='linear', C=c).fit(a, labels)

    def score(m, a):
        return m.predict_proba(a)[:, 1] if learner == 'lr' else m.decision_function(a)

    for left, right in parts:
        np.testing.assert_array_equal(np.sort(left), np.setdiff1d(tr, right))
        a, b = features(x, left, right, False)
        for i, c in enumerate(GRID):
            inner[i, right] = score(fit(a, y[left], c), b)
            scores[i] += roc_auc_score(y[right], inner[i, right])
    i = int(scores.argmax())
    a, b = features(x, tr, te, False)
    model = fit(a, y[tr], GRID[i])
    inn, train, pred = inner[i, tr], score(model, a), score(model, b)
    if learner == 'svm':
        # Monotone Platt scaling fitted only to inner held-out decisions.
        calibration = LogisticRegression(C=1e6, max_iter=1000).fit(inn[:, None], y[tr])
        if calibration.coef_[0, 0] <= 0:
            raise ValueError('Non-positive calibration slope')
        inn, train, pred = [calibration.predict_proba(v[:, None])[:, 1] for v in (inn, train, pred)]
    cut = float(youden(y[tr], inn))
    h = pred >= cut
    return pred, dict(C=GRID[i], threshold=cut, train=evaluate(y[tr], train),
                      inner=evaluate(y[tr], inn), test=evaluate(y[te], pred),
                      acc=float(np.mean(h == y[te])), sen=float(h[y[te] == 1].mean()),
                      spe=float((~h[y[te] == 0]).mean()))


def run(task):
    spec, rows, folds, views = data(task)
    y = np.array([r['y'] for r in rows])
    keys = np.array([r['key'] for r in rows])
    assert len(rows) == dict(asd=917, adhd=543, sz_cobre=127, sz_ucla=171, sz_pooled=298)[task]
    fix = FC / 'runs/task30_adhd_single'
    replacements = {}
    if task == 'adhd':
        index = fix / 'private/index.json'
        assert digest(index) == read(fix / 'source.json')['index_sha256']
        replacements = read(index)
        assert len(set(keys).intersection(replacements)) == len(replacements) == 114
    upper = np.triu_indices(len(views[0][0]), 1)
    matrices = []
    for key, (fc, _, _) in zip(keys, views, strict=True):
        if key in replacements:
            source = replacements[key]
            path = fix / 'private' / source['file']
            assert digest(path) == source['sha256']
            fc = np.load(path, allow_pickle=False)
        matrices.append(np.asarray(fc)[upper])
    x = np.stack(matrices)
    del views, matrices
    splits = {}
    for i, part in enumerate(folds):
        te = np.asarray(part)
        tr = np.setdiff1d(np.arange(len(rows)), te)
        with np.load(ARCH / 'private/E2' / task / f'fold{i}.npz') as receipt:
            np.testing.assert_array_equal(te, receipt['te'])
            np.testing.assert_array_equal(tr, receipt['tr'])
        splits[str(i)] = tr, te
    if task == 'asd':
        path = ARCH / 'private/sites.json'
        assert digest(path) == '7725225fa856ca207186ec2802cbd8a618421fa94ed0b059ade670f31ddf57a4'
        site = read(path)['asd']
        assert [(r['key'], r['y']) for r in rows] == [(k, label) for k, label, _ in site]
        splits['site'] = [np.array([i for i, s in enumerate(site) if s[2] == v]) for v in ('train','test')]
        assert len(splits['site'][1]) == 160
    for learner in ('lr', 'svm'):
        folder = ROOT / 'private' / task / learner
        folder.mkdir(parents=True, exist_ok=True)
        for fold, (tr, te) in splits.items():
            record = folder / (fold + '.json')
            target = folder / (fold + '.npz')
            if record.exists() and target.exists() and read(record)['sha256'] == digest(target):
                continue
            pred, stats = fit_fold(x, y, rows, tr, te, learner)
            with target.with_suffix('.tmp').open('wb') as out:
                np.savez(out, keys=keys[te], y=y[te], p=pred, tr=tr, te=te, fold=fold, method=learner)
            target.with_suffix('.tmp').replace(target)
            dump(record, dict(task=task, seed=11, fold=fold, method=learner, roster=spec['roster_sha256'],
                              sha256=digest(target), **stats))
            print(task, learner, fold, 'complete', flush=True)


if __name__ == '__main__':
    import sys
    os.umask(0o077)
    for task in sys.argv[1:]:
        run(task)
