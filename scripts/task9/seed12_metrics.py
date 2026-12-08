"""Publish paired seed-12 readouts from the registered development predictions."""
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

from design_rest2_72 import read, save
from seed12 import IDENTITY, REFERENCES

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D / 'external16'))
from development_review15 import TASKS, task_metrics


def paired_draws(target, anchor):
    rng = np.random.default_rng(11)
    labels, folds, sites = (np.asarray(target[key]) for key in ('y', 'fold', 'site'))
    first, second = np.asarray(target['p']), np.asarray(anchor['p'])
    estimates = np.zeros((2000, 5))
    for fold in range(5):
        counts = np.zeros((2000, 3))
        pairs = 0
        in_fold = folds == fold
        for site in np.unique(sites[in_fold]):
            cell = in_fold & (sites == site)
            nc, sz = (np.flatnonzero(cell & (labels == label)) for label in (0, 1))
            samples = np.column_stack([rng.choice(ix, (2000, len(ix))) for ix in (nc, sz)])
            a, b = first[samples], second[samples]
            split = len(nc)
            if len(nc) and len(sz):
                counts[:, 0] += (rankdata(a, axis=1)[:, split:] - rankdata(b, axis=1)[:, split:]).sum(1)
                pairs += len(nc) * len(sz)
            calls = (a >= .5).astype(int) - (b >= .5)
            counts[:, 1] += calls[:, split:].sum(1)
            counts[:, 2] -= calls[:, :split].sum(1)
        sensitivity = counts[:, 1] / np.count_nonzero(in_fold & (labels == 1))
        specificity = counts[:, 2] / np.count_nonzero(in_fold & (labels == 0))
        estimates += np.column_stack([counts[:, 0] / pairs, counts[:, 1:].sum(1) / in_fold.sum(),
                                      (sensitivity + specificity) / 2, sensitivity, specificity]) / 5
    return estimates


def paired_metrics(target, anchor):
    return np.quantile(paired_draws(target, anchor), [.025, .975], axis=0).T.tolist()


def identity_readout(tag, ref):
    def load(model):
        path = D / 'id13-v2' / (model + '-hits.private.npz')
        with np.load(path, allow_pickle=False) as hits:
            return dict(hits)

    target, anchor = load(tag), load(ref)
    assert np.array_equal(target['keys'], anchor['keys']) and len(target['keys']) == 72
    indices = np.random.default_rng(11).integers(72, size=(2000, 72))
    results = {}
    for field in ('same_forward', 'same_reverse', 'cross_forward', 'cross_reverse'):
        a, b = target[field], anchor[field]
        delta = a - b
        results[field] = dict(s12=float(a.mean()), s11=float(b.mean()), delta=float(delta.mean()),
                              ci95=np.quantile(delta[indices].mean(1), [.025, .975]).tolist())
    return results


def readout(tag, ref, seeds):
    target, anchor = (D / 'eval' / model for model in (tag, ref))
    receipts = [read(folder / 'complete.json') for folder in (target, anchor)]
    assert [r['seed'] for r in receipts] == seeds
    recon = [read(folder / 'reconstruction.json') for folder in (target, anchor)]
    assert all(r['n'] == 191 and r['rest_n'] == 72 for r in recon)
    comparisons = read(D.parent / 'task10a' / (tag + '-E20-controls.json'))[ref]
    disease = {}
    for task, n in TASKS.items():
        a, b = (read(folder / (task + '.private.json')) for folder in (target, anchor))
        assert len(set(a['keys'])) == n and all(a[k] == b[k] for k in ('keys','fold','site','y'))
        values = [task_metrics(row, row['p']) for row in (a, b)]
        for row, folder in zip(values, (target, anchor)):
            score = read(folder / (task + '.json'))
            np.testing.assert_allclose(row[:2], [score['auc'], score['acc']], rtol=0, atol=1e-12)
        disease[task] = dict(n=n, s12=values[0].tolist(), s11=values[1].tolist(),
                             delta=(values[0]-values[1]).tolist(), ci95=paired_metrics(a, b))
    out = dict(model=tag, reference=ref, checkpoint_sha=[r['sha'] for r in receipts],
               reconstruction=recon, rest_difference_pp=comparisons['rest_difference_pp'],
               mse_difference=comparisons['validation_mse_difference'],
               mse_ci95=comparisons['validation_mse_ci95'], disease=disease)
    return out


def main(tag):
    out = readout(tag, REFERENCES[tag], [12,11])
    if tag == IDENTITY:
        ref = REFERENCES[tag]
        out['identity'] = identity_readout(tag, ref)
    save(D/'eval'/tag/'seed12-summary.json', out)


if __name__ == '__main__':
    main(sys.argv[1])
