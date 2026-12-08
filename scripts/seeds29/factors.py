"""Compare saved, paired held-out predictions against the D1024 two-layer reference."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from intervals import ROOT, TASKS, original, read, resample, weights

ARMS = ('D1024-2L', 'D1024-raw', 'C28-profile', 'C28-edge')


def summarize(points, draws):
    result = {}
    for index, arm in enumerate(ARMS):
        difference = draws[:, index] - draws[:, 0]
        result[arm] = dict(auc=points[index], delta=points[index] - points[0],
                           ci95=np.percentile(difference, [2.5, 97.5]).tolist())
    return result


def main():
    rng = np.random.default_rng(11)
    sz_weights = {}
    task_points, task_draws = [], []
    result = {}
    for task, protocol in [*[(t, 'fivefold') for t in TASKS], ('asd', 'original')]:
        vectors = [original(arm, task, protocol) for arm in ARMS]
        ids = sorted(vectors[0])
        assert all(set(v) == set(ids) for v in vectors)
        assert all(all(v[k][:2] == vectors[0][k][:2] for k in ids) for v in vectors)
        labels = np.array([vectors[0][k][0] for k in ids])
        values = np.array([[v[k][2] for k in ids] for v in vectors])
        points = np.array([roc_auc_score(labels, p) for p in values])
        published = [read(ROOT / 'reports' / f'allmetrics-{arm}.json')[f'{task}-{protocol}']['AUROC'] for arm in ARMS]
        np.testing.assert_allclose(points, published, atol=1e-14, rtol=0)
        if task == 'sz_pooled':
            assert set(ids) == set(sz_weights)
            counts = np.stack([sz_weights[k] for k in ids], axis=1)
        else:
            counts = weights(ids, labels, rng)
            if task in ('sz_cobre', 'sz_ucla'):
                assert not set(ids).intersection(sz_weights)
                sz_weights.update(zip(ids, counts.T))
        draws = resample(values, labels, counts)
        result[f'{task}-{protocol}'] = summarize(points, draws)
        if protocol == 'fivefold':
            task_points.append(points)
            task_draws.append(draws)
    result['five_mean'] = summarize(np.mean(task_points, axis=0), np.mean(task_draws, axis=0))
    (ROOT / 'seeds29/factors.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
