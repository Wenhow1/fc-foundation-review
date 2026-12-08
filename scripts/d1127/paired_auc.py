"""Compare two server-local CSVs with columns person,fold,y,prob. Emit aggregates only."""
import csv
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score


def read(path):
    rows = {}
    with open(path, newline='') as src:
        for row in csv.DictReader(src):
            person = row['person']
            if not person or person in rows:
                raise ValueError('Missing or duplicate person')
            label, prob = int(row['y']), float(row['prob'])
            if label not in (0, 1) or not 0 <= prob <= 1:
                raise ValueError('Invalid label or probability')
            rows[person] = (row['fold'], label, prob)
    return rows


def compare(left, right):
    if left.keys() != right.keys() or not left:
        raise ValueError('Unequal or empty person sets')
    ids = sorted(left)
    if any(left[i][:2] != right[i][:2] for i in ids):
        raise ValueError('Fold or label mismatch')
    y = np.array([left[i][1] for i in ids])
    a, b = (np.array([rows[i][2] for i in ids]) for rows in (left, right))
    groups = [np.flatnonzero(y == v) for v in (0, 1)]
    if any(len(g) == 0 for g in groups):
        raise ValueError('Both diagnostic classes required')
    rng = np.random.default_rng(11)
    def delta(idx):
        return roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])
    samples = [delta(np.concatenate([rng.choice(g, len(g)) for g in groups]))
               for _ in range(2000)]
    return dict(n=len(ids), delta=delta(np.arange(len(ids))),
                ci95=np.percentile(samples, [2.5, 97.5]).tolist(), draws=2000)


if __name__ == '__main__':
    print(json.dumps(compare(read(sys.argv[1]), read(sys.argv[2])), allow_nan=False))
