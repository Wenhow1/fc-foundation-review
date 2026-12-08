"""Audit the Power264 fallback matrices without writing training inputs."""

import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf

from tg0 import loadts, tsdir, tsidx
from tg1_target import Clean, P, token

D = Path(__file__).resolve().parent
ATLAS = "Power264"
LIMIT = 0.05


def nearest_correlation(matrix, tolerance=1e-10, iterations=1000):
    """Higham (2002), Algorithm 3.3, with the unweighted Frobenius norm."""
    y = matrix.copy()
    x = y.copy()
    correction = np.zeros_like(y)
    for iteration in range(1, iterations + 1):
        residual = y - correction
        values, vectors = np.linalg.eigh(residual)
        new_x = (vectors * np.maximum(values, 0)) @ vectors.T
        correction = new_x - residual
        new_y = new_x.copy()
        np.fill_diagonal(new_y, 1)
        error = max(
            np.linalg.norm(new_x - x, ord=np.inf) / np.linalg.norm(new_x, ord=np.inf),
            np.linalg.norm(new_y - y, ord=np.inf) / np.linalg.norm(new_y, ord=np.inf),
            np.linalg.norm(new_y - new_x, ord=np.inf) / np.linalg.norm(new_y, ord=np.inf),
        )
        x, y = new_x, new_y
        if error <= tolerance:
            return (y + y.T) / 2, iteration
    raise RuntimeError("Nearest-correlation projections did not converge")


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def main():
    data = Clean()
    data.use_double_holdout("Clean", design=True)
    assert len(data.train) == 3717 and len(data.validation) == 191
    assert not set(data.train).intersection(data.validation)
    alphas = []
    for key in data.train:
        for path in tsidx.get(key, {}).get(ATLAS, []):
            alphas.append(LedoitWolf().fit(loadts(tsdir / path, 264)).shrinkage_)
    alpha = float(np.median(alphas))
    affected = []
    released = {}
    for split, keys in (("train", data.train), ("validation", data.validation)):
        for key in keys:
            atlas_list = data.rows[key]["atlases"]
            if ATLAS not in atlas_list or (P / (token(key, ATLAS) + ".cov.npy")).exists():
                continue
            raw = next(fc.numpy().astype(float) for atlas, fc, _ in data.views(key) if atlas == ATLAS)
            raw = (raw + raw.T) * 0.5
            np.fill_diagonal(raw, 1)
            eye = np.eye(len(raw))
            before = float(np.linalg.eigvalsh((1 - alpha) * raw + alpha * eye)[0])
            if before > 0:
                continue
            nearest, iterations = nearest_correlation(raw)
            change = float(np.linalg.norm(nearest - raw, "fro"))
            after = float(np.linalg.eigvalsh((1 - alpha) * nearest + alpha * eye)[0])
            assert after > 0
            excluded = change > LIMIT
            affected.append(dict(key=key, split=split, frobenius_change=change, before=before,
                                 after=after, iterations=iterations, excluded=excluded,
                                 other_atlases=len(atlas_list) - 1))
            if not excluded:
                released[token(key, ATLAS)] = (1 - alpha) * nearest + alpha * eye
    assert len(affected) == 36
    root = D / "tg1-higham-audit"
    root.mkdir(exist_ok=True)
    write(root / "matrices.private.json", affected)
    for key, cov in released.items():
        np.save(root / (key + ".cov.npy"), cov)
    excluded = [r for r in affected if r["excluded"]]
    summary = dict(alpha=alpha, lw_training_scans=len(alphas), limit=LIMIT,
                   affected_views=len(affected), accepted_views=len(released),
                   excluded_people=len({r["key"] for r in excluded}),
                   excluded_with_no_alternate_atlas=sum(r["other_atlases"] == 0 for r in excluded),
                   excluded_validation=sum(r["split"] == "validation" for r in excluded),
                   frobenius_quantiles=np.quantile([r["frobenius_change"] for r in affected],
                                                  [0, .25, .5, .75, 1]).tolist(),
                   shrunk_min_after=min(r["after"] for r in affected),
                   max_iterations=max(r["iterations"] for r in affected))
    write(root / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
