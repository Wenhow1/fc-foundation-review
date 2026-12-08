"""Nested raw-FC probes with an identical Glasser comparator in both arms."""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from audit_abide_raw_pair import ATLASES, cohort, read, sha
from classify_abide_people5 import fit, fold_metrics, paired_interval, summarize


def row_space(raw, train, test):
    """Orthogonal re-expression on the standardized training row span, retaining every nonzero mode."""
    scaler = StandardScaler()
    x = scaler.fit_transform(raw[train].astype(np.float64))
    z = scaler.transform(raw[test].astype(np.float64))
    gram = x @ x.T
    eig, vec = np.linalg.eigh(gram)
    keep = eig > np.finfo(float).eps * max(x.shape) * eig[-1]
    root = np.sqrt(eig[keep])
    return vec[:, keep] * root, ((z @ x.T) @ vec[:, keep]) / root


def base_logits(x, y, z, c):
    model = LogisticRegression(C=c, solver='lbfgs', max_iter=3000, tol=1e-10)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(x, y)
    return model.decision_function(z)


def platt(logits, labels):
    design = np.column_stack([logits, np.ones_like(logits)])
    def objective(coef):
        v = design @ coef
        return np.mean(np.logaddexp(0, v) - labels * v), design.T @ (expit(v) - labels) / len(v)
    result = minimize(objective, [1., 0.], jac=True, method='L-BFGS-B',
                      options={'ftol':1e-15, 'gtol':1e-9, 'maxiter':500})
    if not result.success or np.max(np.abs(result.jac)) > 1e-6:
        raise ValueError(f'Calibration failed: {result.message}')
    return result.x


def one_fold(raw, train_labels, train, test, inner, grid):
    # No outer-test labels are accepted by this function.
    oof = np.full((len(grid), len(train)), np.nan)
    for inner_train, inner_test in inner:
        x, z = row_space(raw, train[inner_train], train[inner_test])
        for g, c in enumerate(grid):
            oof[g, inner_test] = base_logits(x, train_labels[inner_train], z, c)
    assert np.isfinite(oof).all()
    inner_losses = np.mean(np.logaddexp(0, oof) - oof * train_labels, axis=1)
    choice = int(inner_losses.argmin())
    slope, intercept = platt(oof[choice], train_labels)
    x, z = row_space(raw, train, test)
    fixed = base_logits(x, train_labels, z, 1.)
    selected = fixed if grid[choice] == 1. else base_logits(x, train_labels, z, grid[choice])
    report = {'C':grid[choice], 'inner_logloss_by_C':inner_losses.tolist(),
              'platt_slope':float(slope), 'platt_intercept':float(intercept)}
    return slope * selected + intercept, expit(fixed), report


def combine(glasser, power=None):
    return glasser.copy() if power is None else (glasser + power) * .5


def run(directory, verify):
    protocol = read(directory / 'protocol.json')
    audit = read(directory / 'audit.json')
    subjects, roster, prior = cohort(directory)
    y = np.array([r['y'] for r in subjects])
    folds = np.array([r['fold'] for r in subjects])
    assert roster == audit['roster_sha256'] and audit['n'] == len(y)
    grid = protocol['C_grid']
    logits = np.full((2, len(y)), np.nan)
    history = np.full_like(logits, np.nan)
    fold_details = [{} for _ in range(5)]
    anchor = {}
    for j, atlas in enumerate(ATLASES):
        cache = prior / 'stage_probe_436' / (atlas + '.features.private.npz')
        with np.load(cache) as saved:
            assert str(saved['roster_hash']) == roster and audit['atlas'][atlas]['cache_rows_exact'] == len(y)
            raw = saved['raw']
        for k in range(5):
            train, test = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            split = StratifiedKFold(5, shuffle=True, random_state=20261112+k)
            inner = list(split.split(train, y[train]))
            scores, fixed, info = one_fold(raw, y[train], train, test, inner, grid)
            logits[j, test] = scores
            history[j, test] = fixed
            fold_details[k][atlas] = info
            fold_details[k]['n_test'] = len(test)
            fold_details[k]['n_train'] = len(train)
            print(atlas, 'outer', k, 'complete', flush=True)
        old = prior / 'stage_probe_436' / (atlas + '.oof.private.npz')
        with np.load(old) as saved:
            previous = saved['raw'][0]
        # Reproduce old probabilities with the original implementation and tolerance.
        # The row-space solver has the same objective but a different stopping trajectory.
        direct = fit(raw.astype(float)[None], y, folds, 1.)[0]
        archived_error = float(np.max(np.abs(previous - direct)))
        compressed_error = float(np.max(np.abs(previous - history[j])))
        print('C=1 checks:', atlas, archived_error, compressed_error, flush=True)
        np.testing.assert_allclose(direct, previous, atol=1e-7, rtol=0)
        auc_replay = fold_metrics(history[j:j+1], y, folds, .5)[0, :, 0]
        previous_auc = fold_metrics(previous[None], y, folds, .5)[0, :, 0]
        np.testing.assert_allclose(auc_replay, previous_auc, atol=1e-12, rtol=0)
        anchor[atlas] = {'direct_vs_archived_max_probability_error':archived_error,
                         'row_space_vs_archived_max_probability_error':compressed_error,
                         'uncalibrated_fixed_C1_AUROC':float(auc_replay.mean())}
    assert np.isfinite(logits).all()
    np.testing.assert_array_equal(combine(logits[0]), logits[0])
    np.testing.assert_array_equal(combine(logits[0], logits[0]), logits[0])
    np.testing.assert_array_equal(combine(*logits), combine(*logits[::-1]))
    probabilities = {'Glasser':expit(logits[0]), 'Power':expit(logits[1]),
                     'Glasser_plus_Power':expit(combine(*logits))}
    scores = {}
    for name, p in probabilities.items():
        metrics = fold_metrics(p[None], y, folds, .5)[0]
        scores[name] = {**summarize(metrics.mean(axis=0)),
                        'person_mean_log_loss':float(log_loss(y,p)),
                        'AUROC_per_fold':metrics[:,0].tolist(),
                        'balanced_accuracy_per_fold':metrics[:,1].tolist()}
    ref = scores['Glasser']
    fused = scores['Glasser_plus_Power']
    delta = {key:fused[key]-ref[key] for key in ['AUROC','balanced_accuracy','person_mean_log_loss']}
    delta['AUROC_interval'] = paired_interval(y,folds,probabilities['Glasser_plus_Power'][None],
                                                probabilities['Glasser'][None],protocol)
    delta['AUROC_per_fold'] = (np.array(fused['AUROC_per_fold'])-ref['AUROC_per_fold']).tolist()
    result = {'n':len(y), 'asd':int(y.sum()), 'roster_sha256':roster, 'split_sha256':protocol['split_sha256'],
              'protocol_sha256':sha(directory/'protocol.json'), 'audit_sha256':sha(directory/'audit.json'),
              'fit_script_sha256':sha(Path(__file__)), 'inner_seed_base':20261112, 'class_counts':[230,206],
              'folds':fold_details, 'metrics':scores, 'fusion_minus_Glasser':delta,
              'C1_prior_replay':anchor,'versions':{'python':sys.version.split()[0], 'numpy':np.__version__,
                                                      'scipy':scipy.__version__, 'sklearn':sklearn.__version__}}
    predictions = directory / 'predictions.private.npz'
    target = directory / 'result.json'
    if verify:
        assert read(target) == result
        with np.load(predictions) as saved:
            for name, p in probabilities.items():
                np.testing.assert_array_equal(p,saved[name])
        print('Verified independent rerun, identical per-person probabilities and aggregate results.', flush=True)
    else:
        np.savez(predictions, **probabilities, y=y, fold=folds, roster_hash=roster)
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.directory.resolve(), args.verify)
