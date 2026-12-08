"""Fit one atlas simplex per outer training fold using inner validation log loss."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from classify_abide_people5 import fold_metrics, load_features, paired_interval, summarize


def fuse(x, weights):
    # Each input vector is already L2-normalized by the frozen HCP projection head.
    mixed = np.einsum('spad,a->spd', x, weights)
    length = np.linalg.norm(mixed, axis=-1, keepdims=True)
    if np.any(length < 1e-12):
        raise ValueError('Degenerate fused representation')
    return mixed / length


def classifier(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, solver='lbfgs', max_iter=1500, tol=1e-8))


def train_weights(xtrain, ytrain, outer, config):
    cv = StratifiedKFold(config['inner_folds'], shuffle=True, random_state=config['inner_seed'] + outer)
    inner = list(cv.split(ytrain, ytrain))
    initial = np.full(xtrain.shape[2], 1 / xtrain.shape[2])

    def objective(weights):
        vectors = fuse(xtrain, weights)
        total = 0.
        for tr, val in inner:
            for vector in vectors:
                estimator = classifier(config['C']).fit(vector[tr], ytrain[tr])
                logits = estimator.decision_function(vector[val])
                total += np.logaddexp(0, (1 - 2*ytrain[val])*logits).sum()
        return total / (len(ytrain)*len(vectors))

    result = minimize(objective, initial, method=config['solver'], bounds=[(0., 1.)]*len(initial),
                      constraints=[{'type':'eq', 'fun':lambda w: w.sum()-1}],
                      options={k:config[k] for k in ('maxiter','ftol','eps')})
    if not result.success or not np.isclose(result.x.sum(), 1.) or result.x.min() < -1e-8:
        raise RuntimeError(result.message)
    weights = np.maximum(result.x,0.)
    weights /= weights.sum()
    initial_loss = objective(initial)
    assert result.fun <= initial_loss + 1e-8
    return weights, {'inner_equal_loss':initial_loss, 'inner_weighted_loss':float(result.fun),
                     'optimizer_iterations':int(result.nit)}


def cohort(run, config):
    cfg = json.loads((run/'abide_people5.json').read_text())
    assert cfg['atlas_priority']==config['atlas_order'] and cfg['seeds']==config['readout_seeds']
    path = run/'folds.private.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==config['split_sha256']
    roster = json.loads(path.read_text())
    present, x, original_equal, _ = load_features(run, roster, cfg, config['split_sha256'])
    keep = present.all(axis=1)
    people = [row for row,valid in zip(roster, keep) if valid]
    assert len(people)==len({p['id'] for p in people})==config['subjects']
    return x[:,keep], original_equal[:,keep], np.array([row['y'] for row in people]), np.array([row['fold'] for row in people]), cfg


def evaluate_fold(out, x, original_equal, y, folds, k, config):
    tr, te = folds!=k, folds==k
    weights, diagnostic = train_weights(x[:,tr], y[tr], k, config)
    result = {}
    for key, w in [('weighted',weights), ('equal',np.full(5,.2)), ('Glasser360',np.array([0,0,0,0,1.]))]:
        vector = {'equal':original_equal, 'Glasser360':x[:,:,4]}.get(key)
        if vector is None:
            vector = fuse(x,w)
        result[key] = np.stack([classifier(config['C']).fit(v[tr], y[tr]).predict_proba(v[te])[:,1] for v in vector])
    np.savez(out/f'fold_{k}.private.npz', test_indices=np.flatnonzero(te), **result)
    record = {'fold':k+1, 'train':int(tr.sum()), 'heldout':int(te.sum()),
              'weights':weights.tolist(), **diagnostic}
    (out/f'weights_{k}.json').write_text(json.dumps(record))


def report(run,out,y,folds,cfg,config):
    labels = ('weighted','equal','Glasser360')
    pred = {k:np.full((3,len(y)),np.nan) for k in labels}
    weights = []
    for k in range(5):
        weights.append(json.loads((out/f'weights_{k}.json').read_text()))
        with np.load(out/f'fold_{k}.private.npz') as z:
            np.testing.assert_array_equal(z['test_indices'],np.flatnonzero(folds==k))
            for name in labels:
                pred[name][:,folds==k]=z[name]
    assert all(np.isfinite(v).all() for v in pred.values())
    with np.load(run/'probes.private.npz') as prev:
        for key, old in [('equal','all_five_fused'),('Glasser360','all_five_Glasser360')]:
            np.testing.assert_allclose(prev[old],pred[key],rtol=0,atol=1e-7)
    score = {key:fold_metrics(v,y,folds,cfg['threshold']) for key,v in pred.items()}
    paired = {}
    for key in ('equal','Glasser360'):
        delta=score['weighted']-score[key]
        paired[key]={'mean':summarize(delta.mean(axis=(0,1))), 'by_fold':delta.mean(axis=0).tolist(),
                     'AUROC_interval':paired_interval(y,folds,pred['weighted'],pred[key],cfg)}
    return {'design':config,'n':len(y),'ASD':int(y.sum()),'weights_per_fold':weights,
            'mean_weight':np.mean([r['weights'] for r in weights],axis=0).tolist(),
            'results':{key:{'mean':summarize(v.mean(axis=(0,1))),'by_fold':v.mean(axis=0).tolist(),
                            'by_readout':v.mean(axis=1).tolist()} for key,v in score.items()},
            'weighted_minus':paired,'previous_baseline_predictions_verified':True}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--fold',type=int,choices=range(5))
    args=p.parse_args()
    config=json.loads((args.out/'abide_five_weighted.json').read_text())
    x,original_equal,y,folds,cfg=cohort(args.run,config)
    if args.fold is not None:
        evaluate_fold(args.out,x,original_equal,y,folds,args.fold,config)
    else:
        print(json.dumps(report(args.run,args.out,y,folds,cfg,config),indent=2,allow_nan=False))
