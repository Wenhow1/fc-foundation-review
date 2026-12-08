"""One-to-one correspondence by off-diagonal FC profiles (same column hypothesis)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match(source, target):
    a, b = np.array(source, dtype=float), np.array(target, dtype=float)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    n = len(a)
    similarity = np.empty_like(a)
    for i in range(n):
        # For row i vs j remove both self coordinates, including in the means.
        keep = ~np.eye(n, dtype=bool)
        keep[:, i] = False
        count = keep.sum(axis=1)
        x = (a[i] - (keep @ a[i] / count)[:, None]) * keep
        y = (b - ((keep * b).sum(axis=1) / count)[:, None]) * keep
        similarity[i] = (x*y).sum(1) / np.sqrt((x*x).sum(1)*(y*y).sum(1))
    _, best = linear_sum_assignment(-similarity)
    edges = np.triu_indices(n, 1)
    def corr(ref):
        return float(np.corrcoef(a[edges], ref[edges])[0, 1])
    return dict(identity_r=corr(b), assigned_r=corr(b[np.ix_(best,best)]),
                assignment=(best+1).tolist(), independent_best=(similarity.argmax(1)+1).tolist())
