"""ABIDE-I references; works on one atlas at a time in the frozen 436-person order."""
import argparse
import csv
from pathlib import Path
from fcfoundation.paths import verify_probe_index

import numpy as np
import torch
from scipy.special import expit
from scipy.optimize import minimize
from unittest.mock import patch
import run_abide_raw_pair as archived_probe
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Batch

from abide_stage_probes import source_matrix
from audit_abide_raw_pair import cohort
from encode_abide_people5 import csv_rows
from gps_baseline_v1 import BASE, ROOT, ARMS, atomic_json, prepare_graph, read, sha
from gps_baseline_v1_score import load_model
from run_abide_raw_pair import one_fold

ATLASES = {'Glasser360':360, 'Power264':264, 'AAL116':116, 'CC200':200}
ARCH = BASE/'abide_raw_glasser_power_436_20261112'


def read_table(path,n):
    with path.open() as stream:
        rows = list(csv.DictReader(stream,delimiter='\t'))
    assert [int(r['fc_row']) for r in rows]==list(range(1,n+1))
    return torch.tensor([[float(r[k+'_mm']) for k in 'xyz'] for r in rows],dtype=torch.float32)/100


def abide_coordinates(atlas):
    n = ATLASES[atlas]
    base = ROOT/'abide_coordinates'
    name = 'ABIDE_'+atlas
    real = read_table(base/(name+'.tsv'),n)
    rng = np.random.default_rng(11)
    if atlas=='Power264':
        known = np.delete(np.arange(n), [4,9])
        perm = np.arange(n)
        perm[known] = rng.permutation(known)
        real[[4,9]] = 0.
        shuffled = real[perm]
    else:
        receipt = read(base/'audit.json')['controls'][name]
        path = base/'shuffled_seed11'/(name+'.tsv')
        assert sha(base/(name+'.tsv'))==receipt['source_sha256'] and sha(path)==receipt['table_sha256']
        shuffled = read_table(path,n)
        assert torch.equal(shuffled,real[rng.permutation(n)])
    return {'true':real,'shuffle':shuffled}


def features(atlas,arm,epoch,dest,people,roster,prior):
    n = ATLASES[atlas]
    upper = np.triu_indices(n,1)
    with np.load(prior/'stage_probe_436'/(atlas+'.features.private.npz')) as data:
        assert str(data['roster_hash'])==roster
        raw = data['raw']
    assert raw.shape==(436,len(upper[0]))
    if arm=='raw':
        return np.tanh(raw.astype(np.float64))
    model,_ = load_model(arm,epoch)
    stamp = sha(Path(arm)/f'epoch_{epoch:03}.pt')
    if (dest/'features.json').exists():
        info = read(dest/'features.json')
        assert info['checkpoint']==stamp and info['roster']==roster
        assert sha(dest/'features.private.npy')==info['feature_sha256']
        return np.load(dest/'features.private.npy',mmap_mode='r')
    index = BASE/'abide_person_inventory_20261111/usable_views.private.csv'
    verify_probe_index(index, prior, 'view_index', read(prior/'freeze.json')['view_index'])
    sources = {(r['atlas'],r['SUB_ID']):r for r in csv_rows(index)}
    banks = {}
    table = abide_coordinates(atlas)
    mask = torch.zeros((n,n),dtype=torch.bool)
    result = np.empty((436,n*32),dtype=np.float32)
    with torch.inference_mode():
        for i,person in enumerate(people):
            fc = source_matrix(sources[atlas,person['id']],n,banks)
            np.testing.assert_array_equal(np.arctanh(np.clip(fc[upper],-.999999,.999999)),raw[i])
            graph = prepare_graph(torch.from_numpy(fc),mask,table,arm)
            result[i] = model.encode(Batch.from_data_list([graph])).numpy().reshape(-1)
    assert np.isfinite(result).all()
    np.save(dest/'features.private.npy',result)
    atomic_json(dest/'features.json',{'checkpoint':stamp,'roster':roster,'feature_sha256':sha(dest/'features.private.npy')})
    return result


original_platt = archived_probe.platt


def calibrated(logits, labels):
    """Use the archived fit; retry a failed line search on the identical convex objective."""
    try:
        return original_platt(logits, labels)
    except ValueError as error:
        if not str(error).startswith('Calibration failed:'):
            raise
    design = np.column_stack([logits, np.ones_like(logits)])

    def derivatives(coef):
        z = design @ coef
        probability = expit(z)
        loss = np.mean(np.logaddexp(0, z) - labels*z)
        gradient = design.T @ (probability-labels)/len(labels)
        weight = probability*expit(-z)
        hessian = (design.T*weight) @ design/len(labels)
        return loss, gradient, hessian

    answer = minimize(lambda c:derivatives(c)[0], np.array([1.,0.]), method='trust-exact',
                      jac=lambda c:derivatives(c)[1], hess=lambda c:derivatives(c)[2],
                      options={'gtol':1e-11,'maxiter':500})
    loss, gradient, _ = derivatives(answer.x)
    if not np.isfinite(answer.x).all() or np.max(np.abs(gradient))>1e-8 or loss>derivatives([1.,0.])[0]+1e-12:
        raise RuntimeError('Unresolved Platt calibration on same training-only objective')
    print('Platt fallback: converged on archived OOF log-loss, max gradient',np.max(np.abs(gradient)),flush=True)
    return answer.x


original_logits = archived_probe.base_logits


def converged_logits(x, y, z, c):
    try:
        return original_logits(x, y, z, c)
    except ConvergenceWarning:
        # Identical penalized binary log-loss in the same training row span.
        fit = LogisticRegression(C=c, solver='newton-cholesky', max_iter=200, tol=1e-10)
        fit.fit(x, y)
        residual = expit(fit.decision_function(x)) - y
        grad = (x.T @ residual + fit.coef_[0] / c) / len(y)
        if max(abs(residual.mean()), np.max(np.abs(grad))) > 1e-7:
            raise RuntimeError('Unresolved logistic gradient on identical training objective')
        print('Verified fallback solver for fold-local logistic loss', flush=True)
        return fit.decision_function(z)


def probe(x,y,fold,grid):
    oof = np.empty(len(y))
    for k in range(5):
        train,test = np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
        splitter = StratifiedKFold(5,shuffle=True,random_state=20261112+k)
        inner = list(splitter.split(train,y[train]))
        with patch.object(archived_probe, "platt", calibrated), patch.object(archived_probe, "base_logits", converged_logits):
            logits,_,_ = one_fold(x,y[train],train,test,inner,grid)
        oof[test] = expit(logits)
    assert np.isfinite(oof).all()
    return oof,[float(roc_auc_score(y[fold==k],oof[fold==k])) for k in range(5)]


def run(atlas,arm,epoch):
    people,roster,prior = cohort(ARCH)
    assert roster==read(ARCH/'result.json')['roster_sha256'] and len(people)==436
    y = np.array([r['y'] for r in people])
    fold = np.array([r['fold'] for r in people])
    grid = read(ARCH/'protocol.json')['C_grid']
    dest = ROOT/'probe'/atlas/f'{arm}_{epoch}'
    dest.mkdir(parents=True,exist_ok=True)
    x = features(atlas,arm,epoch,dest,people,roster,prior)
    scores,byfold = probe(x,y,fold,grid)
    if arm=='raw' and atlas in ('Glasser360','Power264'):
        key = 'Glasser' if atlas=='Glasser360' else 'Power'
        ref = read(BASE/'abide_raw_pearson_436_20261117/results.json')['metrics']['r'][key]
        np.testing.assert_array_equal(byfold,ref['AUROC_per_fold'])
    np.save(dest/'oof.private.npy',scores)
    atomic_json(dest/'real.json',{'AUROC':float(np.mean(byfold)),'by_fold':byfold,'roster':roster})
    if arm!='A0':
        return
    rng = np.random.default_rng(11)
    path = dest/'permutation.private.json'
    outcomes = read(path) if path.exists() else []
    for i in range(100):
        labels = y.copy()
        for k in range(5):
            select = fold==k
            labels[select] = rng.permutation(y[select])
        if i<len(outcomes):
            continue
        _,auc = probe(x,labels,fold,grid)
        outcomes.append(float(np.mean(auc)))
        atomic_json(path,outcomes)
    assert len(outcomes)==100
    atomic_json(dest/'null.json',{'draws':100,'mean':float(np.mean(outcomes)),
                                 'q025_q975':np.quantile(outcomes,[.025,.975]).tolist()})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('atlas',choices=ATLASES)
    parser.add_argument('arm',choices=[*ARMS,'raw'])
    parser.add_argument('epoch',type=int,choices=[0,10])
    args = parser.parse_args()
    run(args.atlas,args.arm,args.epoch)
