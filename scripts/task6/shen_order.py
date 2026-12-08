"""Compare training-side Shen268 means against a simultaneous row/column permutation null."""

from pathlib import Path
import hashlib
import json

import numpy as np
import h5py

fc = Path("/root/autodl-tmp/fc")
idx = fc / "data/coordinate_v2_task17/revision-6ibr87eg"
records = json.loads((idx / "index.private.json").read_text())
rng = np.random.RandomState(11)
with h5py.File(str(fc / "data/ABCD9092.mat")) as f:
    arrays = f["fMRI"]
    rows = sorted(rng.choice(len(arrays), 64, replace=False))
    abcd = np.mean([np.tanh(arrays[i]).astype(np.float64) for i in rows], axis=0)
reference = [
    r
    for r in records
    if r["split"] == "train"
    and r["dataset"] == "YaleNeuroConnect"
    and "Shen268" in r["atlases"]
]
ref = np.zeros_like(abcd)
for row in reference:
    path = idx / row["cache"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    with np.load(path) as z:
        ref += z["fc_Shen268"]
ref /= len(reference)
tri = np.triu_indices(268, 1)


def corr(m):
    return float(np.corrcoef(abcd[tri], m[tri])[0, 1])


observed = corr(ref)
null = []
for i in range(1000):
    order = rng.permutation(268)
    null.append(corr(ref[np.ix_(order, order)]))
result = dict(
    seed=11,
    abcd_n=len(rows),
    yale_training_n=len(reference),
    upper_r=observed,
    permutations=1000,
    null_q025_q975=np.quantile(null, [0.025, 0.975]).tolist(),
    permuted_ge_observed=int(np.sum(np.array(null) >= observed)),
)
from row_match import match
result.update(match(abcd, ref))
print(json.dumps(result, indent=2, allow_nan=False))
