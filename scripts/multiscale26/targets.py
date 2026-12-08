"""Pinned group atlases. Column IDs are one-based and zero denotes unassigned support."""
from pathlib import Path
import json

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from multiscale_views import Volume, sha

REPORT = Path("reports/multiscale_views_v2")
TIAN = {f"TianS{i}": k for i, k in enumerate((16, 32, 50, 54), 1)}
SCH = "Schaefer2018_200Parcels_17Networks_order"
SIZES = {**TIAN, "GordonCommunity": 12, "PowerSystems": 13, "Schaefer200": 200,
         "Gordon333": 333, "Schaefer200Networks": 17}


def ordered_volume(path, count):
    table = Volume.load(path)
    np.testing.assert_array_equal(np.unique(table.data), np.arange(count + 1))
    return table


class Targets:
    def __init__(self, root, geom):
        for name, source in json.loads((REPORT / "sources.json").read_text()).items():
            assert sha(root / name) == source["sha256"], name
        self.geometry = geom
        self.volumes = {}
        self.labels = {}
        for i, (key, count) in enumerate(TIAN.items(), 1):
            prefix = f"Tian_Subcortex_S{i}_3T"
            self.volumes[key] = ordered_volume(root / (prefix + "_1mm.nii.gz"), count)
            self.labels[key] = (root / (prefix + "_label.txt")).read_text().splitlines()

        g = pd.read_excel(root / "Parcels.xlsx", keep_default_na=False).sort_values("ParcelID")
        np.testing.assert_array_equal(g.ParcelID, np.arange(1, 334))
        self.volumes["Gordon333"] = ordered_volume(root / "Parcels_MNI_111.nii", 333)
        self.labels["Gordon333"] = [f"Parcel_{n}" for n in g.ParcelID]
        communities = [s if s not in ("", "None") else None for s in g.Community]
        self.labels["GordonCommunity"] = sorted({s for s in communities if s})
        self.gordon = np.array([0] + [self.labels["GordonCommunity"].index(s) + 1 if s else 0 for s in communities])
        assert (self.gordon[1:] == 0).sum() == 47
        self.native = np.zeros(len(geom["vertex"]), dtype=int)
        for side, name in (("L", "LEFT"), ("R", "RIGHT")):
            raw = nib.load(root / f"Parcels_{side}.func.gii").agg_data().ravel()
            np.testing.assert_array_equal(np.unique(raw), [0, *g.loc[g.Hem == side, "ParcelID"]])
            assert raw.shape == (32492,)
            mask = geom["structure"] == f"CIFTI_STRUCTURE_CORTEX_{name}"
            self.native[mask] = raw[geom["vertex"][mask]]
        self.volumes["Schaefer200"] = ordered_volume(root / (SCH + "_FSLMNI152_1mm.nii.gz"), 200)
        lut = [line.split()[:2] for line in (root / (SCH + ".txt")).read_text().splitlines()]
        assert [int(k) for k, _ in lut] == list(range(1, 201))
        self.labels["Schaefer200"] = [name for _, name in lut]
        networks = [name.split("_")[2] for _, name in lut]
        self.labels["Schaefer200Networks"] = list(dict.fromkeys(networks))
        self.schaefer = np.array([0] + [self.labels["Schaefer200Networks"].index(s) + 1 for s in networks])

        power = pd.read_excel(root / "Neuron_consensus_264.xlsx").iloc[1:265]
        np.testing.assert_array_equal(power.iloc[:, 0].to_numpy(int), np.arange(1, 265))
        centers = power.iloc[:, 6:9].to_numpy(float)
        self.power_tree = cKDTree(centers)
        # No intersecting closed 5 mm spheres at the author's unrounded MNI centers.
        assert not self.power_tree.query_pairs(10)
        self.power = power["Master Assignment"].to_numpy(int).clip(0)
        names = power.groupby("Master Assignment")["Suggested System"]
        assert (names.nunique() == 1).all() and sum(self.power == 0) == 28
        self.labels["PowerSystems"] = names.first().loc[1:13].tolist()
        for key, width in SIZES.items():
            assert len(set(self.labels[key])) == len(self.labels[key]) == width, key

    def sample(self, points, ix):
        ids = {key: vol.sample(points) for key, vol in self.volumes.items()}
        if ix is not None:
            surface = self.geometry["vertex"][ix] >= 0
            for key in TIAN:
                ids[key][surface] = 0
            ids["Schaefer200"][~surface] = 0
            ids["Gordon333"] = self.native[ix]
        ids["GordonCommunity"] = self.gordon[ids["Gordon333"]]
        ids["Schaefer200Networks"] = self.schaefer[ids["Schaefer200"]]
        d, j = self.power_tree.query(points)
        ids["PowerSystems"] = np.where(d <= 5, self.power[j], 0)
        return ids
