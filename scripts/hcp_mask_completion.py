"""Audit visible-edge completion on the original paired HCP validation scans."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh, solve
from fcfoundation.network_features import NetworkGPS, augmented_graph, membership
from fcfoundation.training import data_digest, masks_for

GRID = (1, 4, 8, 16, 32, 64)


def read(path):
    return json.loads(path.read_text())


def pca(x):
    mean = x.mean(axis=0)
    centered = x - mean
    n = len(x)
    values, directions = eigh(centered @ centered.T, subset_by_index=(n-max(GRID), n-1))
    basis = centered.T @ directions[:, ::-1] / np.sqrt(values[::-1])
    np.testing.assert_allclose(basis.T @ basis, np.eye(max(GRID)), atol=1e-8)
    return mean, basis


def projections(visible, observed, mean, basis, ranks):
    design = basis[visible]
    gram = design.T @ design
    rhs = design.T @ (observed - mean[visible])
    hidden = basis[~visible]
    for k in ranks:
        coeff = solve(gram[:k, :k], rhs[:k], assume_a='pos')
        yield mean[~visible] + hidden[:, :k] @ coeff


def pick_rank(x, held_out, ratio, n):
    fit = np.ones(len(x), dtype=bool)
    fit[held_out] = False
    mean, basis = pca(x[fit])
    rng = np.random.default_rng(20261114 + n)
    errors = []
    for person in held_out:
        row = x[person]
        visible = np.ones(len(row), dtype=bool)
        visible[rng.choice(len(row), round(len(row)*ratio), replace=False)] = False
        preds = projections(visible, row[visible], mean, basis, GRID)
        errors.append([np.mean((row[~visible]-pred)**2) for pred in preds])
    scores = np.mean(errors, axis=0)
    return GRID[int(scores.argmin())], dict(zip(GRID, scores.tolist()))


def conventional(visible, values, mean, basis, k, i, j, n):
    hidden = ~visible
    mu = mean[visible]
    design = np.column_stack((np.ones(len(values)), mu))
    a, b = np.linalg.lstsq(design, values, rcond=None)[0]
    left, right = i[visible], j[visible]
    residual = values-mu
    gram = np.zeros((n, n))
    gram[left, right] = gram[right, left] = 1
    np.fill_diagonal(gram, gram.sum(axis=1))
    rhs = np.bincount(left, residual, minlength=n) + np.bincount(right, residual, minlength=n)
    u = solve(gram, rhs, assume_a='pos')
    return {'mean': mean[hidden], 'affine': a+b*mean[hidden],
            'node': mean[hidden]+u[i[hidden]]+u[j[hidden]],
            'pca': next(projections(visible, values, mean, basis, (k,)))}


@torch.inference_mode()
def audit(base, output):
    run = base / 'glasser_matched_epoch10_20261112'
    context = read(run/'hcp/context.json')
    cfg = context['config']
    history = read(run/'hcp/progress.json')
    cache = torch.load(base/'stage4_ofat_20261111/fc.private.pt', mmap=True, weights_only=False)
    train, validation, second = [cache[name] for name in ('train', 'validation', 'second')]
    assert (len(train),len(validation),len(second)) == (1668,72,72)
    keys = lambda rows: [tuple(row['subject_key']) for row in rows]
    assert keys(validation) == keys(second) and len(set(keys(validation))) == 72
    assert len(set(keys(train))) == 1668 and set(keys(train)).isdisjoint(keys(validation))
    assert all(Path(row['scan_directory']).name == 'rfMRI_REST1' for row in validation)
    for name, rows in [('train',train),('validation',validation)]:
        assert data_digest(rows) == context[name+'_data_sha256']
    masks = masks_for(validation,cfg,'validation')
    digest = hashlib.sha256(b''.join(m.numpy().tobytes() for row in masks for m in row)).hexdigest()
    assert digest == history['validation_mask_sha256']
    models, hashes, reference = {}, {}, {}
    for seed, epochs in [(11,(0,1,5,10)), (23,(10,)), (37,(10,))]:
        folder = run if seed == 11 else base / f'glasser_rep_seed{seed}_20261112'
        for epoch in epochs:
            path = folder/'hcp'/f'epoch_{epoch:03d}.pt'
            name = f's{seed}_e{epoch}'
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            model = NetworkGPS(**cfg['model'])
            model.load_state_dict(ckpt['model'])
            models[name] = model.eval().requires_grad_(False)
            if seed == 11:
                stats = ckpt['history'][-1] if epoch else history['initial']
                reference[name] = stats['validation']['by_atlas_mse']
    groups = membership(run/'configs/glasser_cabnp/cortical_rows.tsv','HCP_row_1based',379)
    rng = np.random.default_rng(20261114)
    cohorts = np.array([key[0] for key in keys(train)])
    atlases = [v['atlas_id'] for v in validation[0]['views']]
    assert len(set(atlases)) == 5
    for person in validation+second:
        assert [v['atlas_id'] for v in person['views']] == atlases
    output.mkdir(parents=True, exist_ok=True)
    summary = {'train_n':len(train),'paired_n':len(validation),
               'split_sha256':cache['split_sha256'],'mask_sha256':digest,
               'checkpoint_sha256':hashes,'atlases':{}}
    for idx, atlas in enumerate(atlases):
        n = len(validation[0]['views'][idx]['fc'])
        i, j = np.triu_indices(n,1)
        train_views, eligible = [], []
        for t, person in enumerate(train):
            views = [v for v in person['views'] if v['atlas_id'] == atlas]
            assert len(views) <= 1
            if views:
                train_views.append(views[0])
                eligible.append(t)
        strata = cohorts[eligible]
        hold = np.concatenate([rng.permutation(np.flatnonzero(strata == cohort))[:round(.1*np.sum(strata==cohort))]
                               for cohort in sorted(set(strata))])
        x = np.empty((len(train_views),len(i)))
        for t, view in enumerate(train_views):
            x[t] = view['fc'].numpy()[i,j]
        assert np.isfinite(x).all()
        k, tuning = pick_rank(x,hold,cfg['mask_ratio'],n)
        mean, basis = pca(x)
        del x
        errors = {}
        for t, person in enumerate(validation):
            fc = person['views'][idx]['fc']
            mask = masks[t][idx]
            visible = ~mask.numpy()[i,j]
            pred = conventional(visible,fc.numpy()[i[visible],j[visible]].astype(float),
                                mean,basis,k,i,j,n)
            group = groups if n==379 else None
            graph = augmented_graph(fc.masked_fill(mask,0),mask,group)
            if t == 0:
                alternative = augmented_graph(fc.masked_fill(mask,-.25),mask,group)
                for attr in ('x','edge_index','edge_attr'):
                    assert torch.equal(getattr(graph,attr),getattr(alternative,attr))
            ii, jj = i[~visible], j[~visible]
            for name, model in models.items():
                pred[name] = model([graph])[0].numpy()[ii,jj]
            targets = [fc.numpy()[ii,jj],second[t]['views'][idx]['fc'].numpy()[ii,jj]]
            for name, estimate in pred.items():
                errors.setdefault(name,[]).append([np.mean((target.astype(float)-estimate)**2) for target in targets])
        scores = {name:np.mean(v,axis=0) for name,v in errors.items()}
        for name,ref in reference.items():
            np.testing.assert_allclose(scores[name][0],ref[atlas],atol=1e-7,rtol=0)
        result = {'nodes':n,'eligible_train':len(eligible),'tuning_n':len(hold),'pca_k':k,'training_tune_mse':tuning,'metrics':{}}
        for name,mse in scores.items():
            result['metrics'][name] = {'mse':mse.tolist(),'explained':(1-mse/scores['mean']).tolist()}
        summary['atlases'][atlas] = result
        print(atlas,'selected k',k,'epoch10 MSE',scores['s11_e10'],flush=True)
    (output/'results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    audit(args.base.resolve(),args.output)
