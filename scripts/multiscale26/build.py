"""Build group-only matrices and reproduce Task 23's Schaefer100 geometry before publication."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from multiscale_views import Volume, atlas_support, get_ledgers, sha
from memberships import COORD, rows_from_volume, spheres
from targets import REPORT, SIZES, Targets

OLD = Path("reports/multiview_v1/radius10")
LEDGERS = Path("reports/task16_atlas_order/reference")


def load_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_table(rows, name):
    pd.DataFrame(rows).to_csv(REPORT / name, sep="\t", index=False, float_format="%.9g")


def support(cell, geom, tables, ref, volumes, own):
    dataset, atlas = cell.split("/")
    if dataset.startswith("HCP-") or dataset == "ABIDE-I":
        key = ("HCP_" if dataset.startswith("HCP-") else "ABIDE_") + atlas
        table = tables[key]
        xyz, roi, weight = atlas_support(key, table, ref, geom)
        for row in table.itertuples():
            idx = np.flatnonzero(roi == row.fc_row)
            yield row, xyz[idx], weight[idx], idx if key.startswith("HCP_") else None
    elif atlas in ("Shen268", "Shen368", "iPA391"):
        path = {"Shen268": COORD / "A09_Shen268.tsv", "Shen368": LEDGERS / "A09_Shen368.tsv",
                "iPA391": LEDGERS / "A07_iPA391.tsv"}[atlas]
        table = pd.read_csv(path, sep="\t")
        np.testing.assert_array_equal(table.fc_row, np.arange(1, len(table) + 1))
        yield from rows_from_volume(table, Volume.load(volumes / Path(table.support_path[0]).name))
    elif dataset == "OWN-A24":
        for row in pd.read_csv(COORD / (atlas + ".tsv"), sep="\t").itertuples():
            path = own / row.mask_file
            assert sha(path) == row.mask_sha256
            xyz, _ = Volume.load(path).points()
            assert len(xyz) == row.voxels
            np.testing.assert_allclose(xyz.mean(0), [row.x_mm, row.y_mm, row.z_mm], atol=1e-5)
            meta = tables["ABIDE_AAL116"].iloc[row.reference_best_row - 1]
            yield meta, xyz, np.ones(len(xyz)), None
    elif dataset == "MS-A12":
        xyz, keys = Volume.load(ref / "aal.nii.gz").points()
        for row in pd.read_csv(COORD / (atlas + "_ruleB.tsv"), sep="\t").itertuples():
            if not row.coordinate_valid:
                yield None, np.empty((0, 3)), np.empty(0), None
                continue
            meta = tables["ABIDE_AAL116"].iloc[row.reference_row - 1]
            assert meta.label_key == row.label_key
            pts = xyz[keys == row.label_key]
            yield meta, pts, np.ones(len(pts)), None
    else:
        assert dataset in ("ADHD-200", "ADNI2", "COBRE", "SZ_UCLA")
        yield from spheres(atlas, 10, tables)


def fractions(ids, w, width):
    return np.bincount(ids, weights=w, minlength=width + 1)[1:] / w.sum()


def main(ref, volumes, own, targets, sch100):
    inventory = load_json(OLD / "matrices/index.json")
    fine = load_json(OLD / "fine_scale/matrices/index.json")
    assert set(inventory) == set(fine) == set(load_json(Path("reports/scale_sweep_v1/validation_baselines.json")))
    assert len(inventory) == 26
    for line in Path("reports/multiscale_views/reference_sha256.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name in ("geometry.npz", "aal.nii.gz", "CC200.nii.gz"):
            assert sha(ref / name) == digest
    assert sha(sch100) == load_json(OLD / "fine_scale/source.json")["files"][sch100.name]["sha256"]
    control = Volume.load(sch100)
    with np.load(ref / "geometry.npz", allow_pickle=False) as z:
        geom = {k: z[k] for k in z.files if k in ("vertex", "structure", "support_measure", "xyz_mni_mm") or k.startswith("row_")}
    tables = get_ledgers(geom)
    target = Targets(targets, geom)
    matrices = REPORT / "matrices"
    matrices.mkdir(parents=True, exist_ok=True)
    output, built, tissues, provenance = {}, {}, [], []
    for cell, entry in inventory.items():
        file = entry["file"]
        if file not in built:
            prev = OLD / "fine_scale/matrices" / fine[cell]["file"]
            assert sha(prev) == fine[cell]["sha256"]
            with np.load(prev) as z:
                expected = z["Schaefer100"]
            n = len(expected)
            bundle = {key: np.zeros((n, count), np.float32) for key, count in SIZES.items()}
            rows = list(support(cell, geom, tables, ref, volumes, own))
            assert len(rows) == n
            for i, (row, pts, w, ix) in enumerate(rows):
                tissues.append(dict(file=file, fc_row=i + 1, tissue=row.tissue if row is not None else "unresolved"))
                if not len(pts):
                    assert not expected[i].any()
                    continue
                assert np.isfinite(pts).all() and np.isfinite(w).all() and (w > 0).all()
                ids = control.sample(pts)
                if ix is not None:
                    ids[geom["vertex"][ix] < 0] = 0
                np.testing.assert_array_equal(fractions(ids, w, 100).astype(np.float32), expected[i])
                for scale, labels in target.sample(pts, ix).items():
                    bundle[scale][i] = fractions(labels, w, SIZES[scale])
            for key in SIZES:
                m = bundle[key]
                assert (m >= 0).all() and (m.sum(1) <= 1.000001).all()
                ident = Path(file).stem
                salt_key = ident.rsplit("-", 1)[0] if ident.startswith("sphere-") else ident
                salt = int.from_bytes(hashlib.sha256((salt_key + "|" + key).encode()).digest()[:4], "little")
                perm = np.random.default_rng(np.random.SeedSequence([11, salt])).permutation(n)
                bundle[key + "_perm"] = perm.astype(np.int32)
                bundle[key + "_random"] = m[perm]
            np.savez_compressed(matrices / file, **bundle)
            built[file] = sha(matrices / file)
        output[cell] = dict(status=entry["status"], file=file, sha256=built[file])
        provenance.append(dict(cell=cell, reference_sha256=fine[cell]["sha256"], schaefer100_float32_exact=True))
    save_json(matrices / "index.json", output)
    save_json(matrices / "scales.json", SIZES)
    write_table(tissues, "row_tissues.tsv")
    write_table(provenance, "geometry_replay.tsv")
    write_table([dict(scale=k, column=i, label=name) for k in SIZES for i, name in enumerate(target.labels[k], 1)], "labels.tsv")
    write_table([dict(scale=key, parcel=i, group=int(group)) for key, mapping in
                 [("GordonCommunity", target.gordon), ("Schaefer200Networks", target.schaefer)]
                 for i, group in enumerate(mapping[1:], 1)], "parcel_groups.tsv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ref", "volumes", "own", "targets", "sch100"):
        parser.add_argument(arg, type=Path)
    main(**vars(parser.parse_args()))
