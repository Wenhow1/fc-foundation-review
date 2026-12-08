"""Plot three independently sampled participants per dataset in stored ROI order."""
import hashlib
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("/root/autodl-tmp/fc")
source = root / "data/coordinate_v2_task17/revision-6ibr87eg"
rng = np.random.RandomState(20261201)
with h5py.File(str(root / "data/ABCD9092.mat"), "r") as mat:
    z = mat["fMRI"]
    assert z.shape == (9092, 268, 268)
    abcd = [np.tanh(z[i]) for i in rng.choice(len(z), 3, replace=False)]

records = json.loads((source / "index.private.json").read_text())
yale_pool = sorted((r for r in records if r["dataset"] == "YaleNeuroConnect"
                    and r["split"] == "train" and "Shen268" in r["atlases"]), key=lambda r: r["id"])
assert len(yale_pool) == 389
yale = []
for i in rng.choice(len(yale_pool), 3, replace=False):
    row = yale_pool[i]
    path = source / row["cache"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    with np.load(path, allow_pickle=False) as cache:
        yale.append(cache["fc_Shen268"])

fig, axes = plt.subplots(3, 2, figsize=(7.6, 10.7))
fig.subplots_adjust(top=.924, bottom=.095, left=.095, right=.975, hspace=.25, wspace=.09)
fig.suptitle("Individual functional connectivity", y=.985, fontsize=17, fontweight="bold")
fig.text(.5, .947, "Shen268  ·  268 × 268 ROIs  ·  original file order", ha="center", fontsize=11)
for j, (name, matrices) in enumerate([("ABCD",abcd),("YaleNeuroConnect",yale)]):
    for i, r in enumerate(matrices):
        assert r.shape == (268,268) and np.isfinite(r).all() and np.max(np.abs(r))<=1.00001
        np.testing.assert_allclose(r, r.T, atol=1e-6, rtol=0)
        ax=axes[i,j]
        im=ax.imshow(r, cmap="RdBu_r", vmin=-.5, vmax=.5, origin="upper",
                     interpolation="nearest", extent=(.5,268.5,268.5,.5))
        ax.set_title(f"{name}   ·   {i+1:02d}", fontsize=11, pad=4)
        ax.set_xticks([1,67,134,201,268]); ax.set_yticks([1,67,134,201,268])
        ax.tick_params(axis="both", labelsize=8, length=2, pad=2)
        if j==0:ax.set_ylabel("ROI row",fontsize=9)
        if i==2:ax.set_xlabel("ROI column",fontsize=9)
        for spine in ax.spines.values():spine.set_linewidth(.4)
bar=fig.colorbar(im,cax=fig.add_axes([.30,.045,.40,.013]),orientation="horizontal",
                 extend="both",ticks=[-.5,-.25,0,.25,.5])
bar.set_label("Pearson correlation (r)", fontsize=10, labelpad=2)
bar.ax.tick_params(labelsize=9,length=2)
fig.savefig(sys.argv[1], dpi=260, facecolor="white")
plt.close(fig)
