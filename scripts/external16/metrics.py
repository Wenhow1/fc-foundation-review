"""Participant bootstrap shared by external scoring and aggregate publication."""
import numpy as np

SEED = 11
REPLICATES = 2000


def balanced_indices(y):
    """Keep every minority participant and sample the majority without replacement."""
    left, right = (np.flatnonzero(y == label) for label in (0, 1))
    assert left.size and right.size and left.size + right.size == len(y)
    minority, majority = sorted((left, right), key=len)
    rng = np.random.default_rng(SEED)
    retained = (np.tile(majority, (REPLICATES, 1)) if len(minority) == len(majority)
                else np.stack([rng.choice(majority, len(minority), replace=False)
                               for _ in range(REPLICATES)]))
    return np.column_stack((np.tile(minority, (REPLICATES, 1)), retained))


def balanced_bootstrap(indices):
    """One within-class paired bootstrap for each replicate of the 1:1 draw."""
    size = indices.shape[1] // 2
    rng = np.random.default_rng(SEED + 1)
    within_class = rng.integers(size, size=(len(indices), 2 * size))
    within_class[:, size:] += size
    return np.take_along_axis(indices, within_class, axis=1)


def evaluate_indices(y, pred, ix):
    n = len(y)
    pos=y[ix]==1
    npos=pos.sum(1)
    nneg=ix.shape[1]-npos
    assert (npos > 0).all() and (nneg > 0).all()
    ch={}
    for tag,values in pred.items():
        assert values.shape == (n,) and np.isfinite(values).all()
        sample=values[ix]
        binary=sample>=.5
        correct=binary==pos
        levels, rank=np.unique(values,return_inverse=True)
        group=rank[ix]
        positive=np.zeros((len(ix),len(levels)),dtype=np.int32)
        negative=np.zeros_like(positive)
        reps=np.arange(len(ix))[:,None]
        np.add.at(positive,(reps,group),pos)
        np.add.at(negative,(reps,group),~pos)
        au=(positive*(negative.cumsum(1)-.5*negative)).sum(1)/(npos*nneg)
        sens=(correct&pos).sum(1)/npos
        spec=(correct&~pos).sum(1)/nneg
        accuracy = correct.mean(1)
        balanced = np.where(npos == nneg, accuracy, (sens + spec) / 2)
        ch[tag] = np.column_stack((au, accuracy, balanced, sens, spec))
    return ch


def intervals(draws):
    return np.quantile(draws, (.025, .975), axis=0).T.tolist()


def boot(rows, pred):
    y = np.array([r['y'] for r in rows])
    n = len(y)
    draws = np.random.default_rng(SEED).integers(n, size=(REPLICATES, n))
    ix = np.vstack((np.arange(n), draws))
    positives = y[ix].sum(1)
    ix = ix[(positives > 0) & (positives < n)]
    dist = evaluate_indices(y, pred, ix)
    scores = {tag: {'metrics': d[0].tolist(), 'ci95': intervals(d[1:])}
              for tag, d in dist.items()}
    return scores, dist
