"""Pointwise overlap with the five released targets, averaged over distinct support rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build import OLD, fractions, load_json, support, write_table
from memberships import SCALES
from multiscale_views import Volume, get_ledgers, references, sha, yeo_domain
from targets import REPORT, SIZES, Targets


def legacy_ids(row, pts, ix, geom, nets, native, anatomy, fine):
    a = anatomy.sample(pts)
    domain = yeo_domain(row, a)
    if domain is None and row.tissue == "subcortex" and np.isin(a, [363, 364, 369, 373, 374, 378]).mean() > .5:
        domain = "striatum"
    ids = {}
    for key in SCALES:
        if key.startswith("Yeo") and domain is not None:
            ids[key] = nets[key, domain].sample(pts)
        elif key.startswith("Yeo"):
            ids[key] = np.zeros(len(pts), int)
        elif ix is not None:
            ids[key] = native[key][ix]
        elif key == "Block96":
            ids[key] = nets[key, "cortex"].sample(pts)
        elif (key, row.tissue) in nets:
            ids[key] = nets[key, row.tissue].sample(pts)
        else:
            ids[key] = np.zeros(len(pts), int)
    ids["Schaefer100"] = fine.sample(pts)
    if ix is not None:
        ids["Schaefer100"][geom["vertex"][ix] < 0] = 0
    return ids


def main(ref, volumes, own, targets, sch100):
    for line in Path("reports/multiscale_views/reference_sha256.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert sha(ref / name) == digest
    with np.load(ref / "geometry.npz", allow_pickle=False) as z:
        geom = {k: z[k] for k in z.files if k.startswith("row_") or k in
                ("vertex", "structure", "voxel_ijk", "volume_affine", "xyz_mni_mm", "support_measure")}
    tables = get_ledgers(geom)
    nets, _, native, anatomy = references(ref, geom, tables)
    target = Targets(targets, geom)
    fine = Volume.load(sch100)
    widths = {**SCALES, "Schaefer100": 100}
    previous = [load_json(OLD / d / "index.json") for d in ("matrices", "fine_scale/matrices")]
    index = load_json(REPORT / "matrices/index.json")
    joint = {(n, o): np.zeros((k + 1, w + 1)) for n, k in SIZES.items() for o, w in widths.items()}
    visited = set()
    coverage, increments = [], []
    tissues = pd.read_csv(REPORT / "row_tissues.tsv", sep="\t")
    for cell, entry in index.items():
        file = entry["file"]
        with np.load(REPORT / "matrices" / file) as z:
            new = {k: z[k] for k in SIZES}
        old = {}
        for idx, folder in zip(previous, ("matrices", "fine_scale/matrices")):
            p = OLD / folder / idx[cell]["file"]
            assert sha(p) == idx[cell]["sha256"]
            with np.load(p) as z:
                old.update({k: z[k] for k in widths if k in z})
        deep = tissues.loc[tissues.file == file, "tissue"].values == "subcortex"
        for key, m in {**old, **new}.items():
            mass = m.sum(1, dtype=float)
            for group, mask in (("all", np.ones(len(m), bool)), ("subcortex", deep)):
                vals = mass[mask]
                coverage.append(dict(cell=cell, file=file, scale=key, tissue=group, rows=len(vals),
                                     covered=int((vals > 0).sum()), fraction=(vals > 0).mean() if len(vals) else None,
                                     mean_mass=vals.mean() if len(vals) else None,
                                     mass_sum=vals.sum()))
        o = np.logical_or.reduce([m.any(1) for m in old.values()])
        n = np.logical_or.reduce([m.any(1) for m in new.values()])
        for group, mask in (("all", np.ones(len(o), bool)), ("subcortex", deep)):
            increments.append(dict(cell=cell, file=file, tissue=group, rows=int(mask.sum()),
                                   old=int((mask & o).sum()), new=int((mask & n).sum()),
                                   combined=int((mask & (o | n)).sum()), gained=int((mask & ~o & n).sum()),
                                   still_uncovered=int((mask & ~o & ~n).sum())))
        if file in visited:
            continue
        visited.add(file)
        for i, (row, pts, w, ix) in enumerate(support(cell, geom, tables, ref, volumes, own)):
            if not len(pts):
                for g in joint.values():
                    g[0, 0] += 1
                continue
            before = legacy_ids(row, pts, ix, geom, nets, native, anatomy, fine)
            after = target.sample(pts, ix)
            for key, ids in {**before, **after}.items():
                m = (new if key in new else old)[key]
                np.testing.assert_array_equal(fractions(ids, w, m.shape[1]).astype(np.float32), m[i])
            weight = w / w.sum()
            for (n, o), g in joint.items():
                # Only touched label pairs receive mass; no cross-product of per-ROI marginals.
                np.add.at(g, (after[n], before[o]), weight)
    stats, best = [], []
    for (n, o), g in joint.items():
        a, b, both = g[1:, :].sum(), g[:, 1:].sum(), g[1:, 1:].sum()
        stats.append(dict(new=n, old=o, both_mass=both, new_mass=a, old_mass=b,
                          fraction_new_in_old=both/a, fraction_old_in_new=both/b,
                          jaccard=both/(a+b-both)))
        for j, freq in enumerate(g[1:], 1):
            k = int(np.argmax(freq[1:])) + 1
            best.append(dict(new=n, column=j, old=o, top_old_column=k if freq[k] else 0,
                             top_share_of_new=freq[k]/freq.sum() if freq.sum() else None,
                             unassigned_old_share=freq[0]/freq.sum() if freq.sum() else None))
    write_table(coverage, "coverage.tsv")
    write_table(increments, "coverage_union.tsv")
    write_table(stats, "spatial_overlap.tsv")
    write_table(best, "top_overlap.tsv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("ref", "volumes", "own", "targets", "sch100"):
        p.add_argument(a, type=Path)
    main(**vars(p.parse_args()))
