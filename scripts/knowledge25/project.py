"""Build reusable trilinear MNI-to-support means on project atlas resources only."""

import itertools
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maps import OUT, digest, save_json, table
from multiscale_views import CAB, Volume, atlas_support, get_ledgers, xyz_at
from multiview23.memberships import rows_from_volume, spheres

COORD = Path("configs/coordinates")
REV = Path("reports/multiview_v1/radius10")
SCALES = {"Yeo7_strict": 7, "Yeo17_strict": 17, "CAB12": 12, "Schaefer100": 100}


def l1(w):
    positive = np.maximum(w, 0)
    sums = np.nansum(positive, axis=1, keepdims=True)
    return np.divide(
        positive, sums, out=np.where(np.isnan(w), np.nan, 0.0), where=sums > 0
    )


class Sampler:
    def __init__(self, mask_img, example):
        self.mask = np.asarray(mask_img.dataobj).astype(bool)
        self.inverse = np.linalg.inv(mask_img.affine)
        self.ids = np.full(self.mask.shape, -1, dtype=int)
        self.ids[self.mask] = np.arange(self.mask.sum())
        self.example = np.zeros(self.mask.shape)
        self.example[self.mask] = example

    def row(self, points, weights):
        size = self.mask.sum()
        if not len(points):
            return sparse.csr_matrix((1, size)), np.nan
        q = xyz_at(self.inverse, points)
        lo = np.floor(q).astype(int)
        frac = q - lo
        weights = weights / weights.sum()
        # Match scipy constant mode: points outside the image FOV contribute zero.
        in_fov = ((q >= 0) & (q <= np.asarray(self.mask.shape) - 1)).all(axis=1)
        accum = np.zeros(size)
        for delta in itertools.product(range(2), repeat=3):
            ijk = lo + delta
            ok = in_fov & (ijk < self.mask.shape).all(axis=1)
            idx = self.ids[tuple(ijk[ok].T)]
            w = weights[ok] * np.prod(np.where(delta, frac[ok], 1 - frac[ok]), axis=1)
            keep = idx >= 0
            accum += np.bincount(idx[keep], weights=w[keep], minlength=size)
        check = weights @ map_coordinates(
            self.example, q.T, order=1, mode="constant", cval=0
        )
        np.testing.assert_allclose(accum @ self.example[self.mask], check, atol=1e-10)
        return sparse.csr_matrix(accum), float(check)


def segments(xyz, labels, weights, ids):
    order = np.argsort(labels, kind="stable")
    labels = labels[order]
    for label in ids:
        ix = order[
            np.searchsorted(labels, label) : np.searchsorted(
                labels, label, side="right"
            )
        ]
        yield xyz[ix], weights[ix]


def support(cell, frame, ref, geom, ledgers, own, additional):
    ds, atlas = cell.split("/")
    if ds.startswith("HCP-") or ds == "ABIDE-I":
        key = ("HCP_" if ds.startswith("HCP-") else "ABIDE_") + atlas
        xyz, rows, weights = atlas_support(key, ledgers[key], ref, geom)
        yield from segments(xyz, rows, weights, frame.fc_row)
    elif ds in ("LEMON", "YaleNeuroConnect"):
        path = Path(frame.support_path.iloc[0])
        additional[str(path)] = digest(path)
        for _, pts, w, _ in rows_from_volume(frame, Volume.load(path)):
            yield pts, w
    elif ds == "OWN-A24":
        for r in frame.itertuples():
            path = own / r.mask_file
            assert digest(path) == r.mask_sha256
            pts, _ = Volume.load(path).points()
            assert len(pts) == r.voxels
            yield pts, np.ones(len(pts))
    elif ds == "MS-A12":
        xyz, keys = Volume.load(ref / "aal.nii.gz").points()
        for r in frame.itertuples():
            pts = xyz[keys == r.label_key] if r.coordinate_valid else np.empty((0, 3))
            yield pts, np.ones(len(pts))
    else:
        assert ds in ("ADHD-200", "ADNI2", "COBRE", "SZ_UCLA")
        for _, p, w, _ in spheres(atlas, 10.0, ledgers):
            yield p, w


def network_volumes(ref, fine):
    grid = Volume.load(fine)
    # All targets measured by physical voxel volume on one MNI 1-mm lattice.
    np.testing.assert_allclose(nib.affines.voxel_sizes(grid.affine), 1)
    yield "Schaefer100", grid
    cab = nib.load(ref / CAB)
    axis = cab.header.get_axis(1)
    deep = ~axis.surface_mask
    deep_labels = np.zeros(axis.volume_shape, np.int16)
    deep_labels[tuple(axis.voxel[deep].T)] = np.asarray(cab.dataobj)[0, deep]
    mmp = Volume.load(ref / "MMP_in_MNI_corr.nii.gz")
    blocks = pd.read_csv("configs/glasser_cabnp/spatial_blocks.tsv", sep="\t")
    lut = np.zeros(mmp.data.max() + 1, np.int16)
    lut[blocks.volume_key] = blocks.network
    layers = {
        "CAB12": [Volume(lut[mmp.data], mmp.affine), Volume(deep_labels, axis.affine)]
    }
    for k in [7, 17]:
        layers[f"Yeo{k}_strict"] = [
            Volume.load(ref / "Human" / f"Yeo-{k}_space-MNI152NLin6_res-1x1x1.nii.gz"),
            *[
                Volume.load(
                    ref
                    / f"{name}_{k}Networks_MNI152_FreeSurferConformed1mm_TightMask.nii.gz"
                )
                for name in ("Choi2012", "Buckner2011")
            ],
        ]
    for scale, parts in layers.items():
        labels = np.zeros(grid.data.shape, np.int16)
        for start in range(0, len(labels), 8):
            chunk = labels[start : start + 8]
            ijk = np.indices(chunk.shape).reshape(3, -1).T
            ijk[:, 0] += start
            xyz = xyz_at(grid.affine, ijk)
            for layer in parts:
                vals = layer.sample(xyz).reshape(chunk.shape)
                np.copyto(chunk, vals.astype(np.int16), where=vals > 0)
        yield scale, Volume(labels, grid.affine)


def main(inputs, cache, base):
    fine_info = json.loads((REV / "fine_scale/source.json").read_text())
    (name,) = [n for n in fine_info["files"] if n.endswith(".nii.gz")]
    fine = inputs / name
    assert digest(fine) == fine_info["files"][name]["sha256"]
    ref = base / "data/multiscale_20261117"
    (own,) = (base / "intake_20261110/extracted/A24").glob(
        "FC_Parameter*/FC_Parameter_Extraction/FC_parameter_extraction/Reslice_detached_AAL"
    )
    for line in (
        Path("reports/multiscale_views/reference_sha256.txt").read_text().splitlines()
    ):
        h, n = line.split(maxsplit=1)
        if n != "Human.zip" and not n.endswith(".xlsx"):
            assert digest(ref / n) == h, n
    with np.load(ref / "geometry.npz", allow_pickle=False) as z:
        geom = {
            k: z[k]
            for k in z.files
            if k in ("support_measure", "xyz_mni_mm") or k.startswith("row_")
        }
    ledgers = get_ledgers(geom)
    terms = pd.read_csv(OUT / "terms.tsv", sep="\t")
    mask = nib.load(inputs / "neuroquery_model/mask_img.nii.gz")
    vectors = np.load(cache / "vectors.npy", mmap_mode="r")
    wm = int(terms.query("query == 'working memory'").term_id.iloc[0])
    sampler = Sampler(mask, vectors[wm])
    controls = json.loads((inputs / "controls.json").read_text())
    comparison = []
    ctrl_vectors = []
    for row in controls:
        if row["status"] == "ok":
            im = nib.load(inputs / "ns" / row["file"])
            world = xyz_at(mask.affine, np.argwhere(sampler.mask))
            v = map_coordinates(
                im.get_fdata(), xyz_at(np.linalg.inv(im.affine), world).T, order=1
            )
            nq = vectors[terms.loc[terms["query"] == row["term"], "term_id"].iloc[0]]
            nonzero_native = int(np.count_nonzero(np.asarray(im.dataobj)))
            variable = bool(np.ptp(v) and np.ptp(nq))
            comparison.append(
                {
                    "term": row["term"],
                    "nonzero_native": nonzero_native,
                    "nonzero_on_common_mask": int(np.count_nonzero(v)),
                    "status": "variable" if variable else "undefined_constant_map",
                    "pearson_mask": np.corrcoef(v, nq)[0, 1] if variable else np.nan,
                }
            )
            ctrl_vectors.append(v)
    if comparison:
        table(comparison, OUT / "neurosynth_comparison.tsv")
    save_json(controls, OUT / "neurosynth_sources.json")
    combined = np.vstack([vectors, *ctrl_vectors]) if ctrl_vectors else vectors
    index = json.loads((REV / "matrices/index.json").read_text())
    rows = json.loads((REV / "checks/rows.json").read_text())
    published, extras, reconstructed = {}, {}, []
    matrices = {}
    colmeta = []
    direct = {}
    (OUT / "matrices").mkdir(exist_ok=True)

    def project(key, iterator, labels, family):
        ops = []
        for j, ((pts, w), label) in enumerate(zip(iterator, labels, strict=True), 1):
            op, _ = sampler.row(pts, w)
            ops.append(op)
            colmeta.append(
                {
                    "support": key,
                    "column": j,
                    "label": label,
                    "samples": len(w),
                    "measure": float(w.sum()),
                    "model_mask_fraction": float(op.sum()),
                }
            )
        op = sparse.vstack(ops)
        raw = (op @ combined.T).T
        empty = np.array([r["samples"] == 0 for r in colmeta[-len(ops) :]])
        raw[:, empty] = np.nan
        normed = l1(raw)
        assert (
            (abs(np.nansum(normed, axis=1) - 1) < 1e-10)
            | (np.nansum(normed, axis=1) == 0)
        ).all()
        file = OUT / "matrices" / (key + ".npz")
        n = len(terms)
        np.savez_compressed(
            file,
            raw=raw[:n].astype("f4"),
            positive_l1=normed[:n].astype("f4"),
            term_id=terms.term_id.to_numpy(),
            labels=np.asarray(labels, dtype=str),
            control_terms=np.array([r["term"] for r in comparison], dtype=str),
            control_raw=raw[n:].astype("f4"),
            control_positive_l1=normed[n:].astype("f4"),
        )
        return raw[:n], {
            "file": "matrices/" + file.name,
            "sha256": digest(file),
            "columns": len(labels),
            "family": family,
        }

    for cell, item in index.items():
        key = Path(item["file"]).stem
        meta = rows[cell]
        assert meta["ordered_xyz_agree"]
        p = COORD / meta["coordinate_table"]
        if not p.exists():
            p = Path("reports/task16_atlas_order/reference") / p.name
        frame = pd.read_csv(p, sep="\t")
        np.testing.assert_array_equal(frame.fc_row, np.arange(1, len(frame) + 1))
        assert len(frame) == meta["rows"]
        label_column = "label" if "label" in frame else "reference_best_label"
        labels = frame[label_column].tolist()
        if key not in matrices:
            raw, details = project(
                key,
                support(cell, frame, ref, geom, ledgers, own, extras),
                labels,
                "ROI",
            )
            matrices[key] = (raw, details, labels)
        raw, details, prior = matrices[key]
        assert labels == prior
        published[cell] = dict(
            **details,
            support=key,
            ledger=str(p),
            ledger_sha256=digest(p),
            status=item["status"],
        )
        print(cell, flush=True)
    for scale, vol in network_volumes(ref, fine):
        xyz, keys = vol.points()
        K = SCALES[scale]
        np.testing.assert_array_equal(np.unique(keys), np.arange(1, K + 1))
        if scale == "Schaefer100":
            labels = pd.read_csv(
                "reports/multiview_v1/fine_scale/labels.tsv", sep="\t"
            ).label.tolist()
        elif scale == "CAB12":
            labels = [
                cab_label[0]
                for _, cab_label in sorted(
                    nib.load(ref / CAB).header.get_axis(0).label[0].items()
                )
                if _ in range(1, 13)
            ]
        else:
            labels = [f"{scale}_{i:02}" for i in range(1, K + 1)]
        raw, details = project(
            scale,
            segments(xyz, keys, np.ones(len(keys)), range(1, K + 1)),
            labels,
            "network",
        )
        direct[scale] = raw
        published[scale] = dict(**details, support=scale)
    # Independent diagnostic: project the ROI values through the actual task-23 soft tables.
    for cell, item in index.items():
        raw = matrices[Path(item["file"]).stem][0]
        for scale, size in SCALES.items():
            root = REV / (
                "fine_scale/matrices" if scale == "Schaefer100" else "matrices"
            )
            record = json.loads((root / "index.json").read_text())[cell]
            p = root / record["file"]
            assert digest(p) == record["sha256"]
            with np.load(p) as z:
                M = z[scale].astype(float)
            assert M.shape == (raw.shape[1], size)
            w = M[np.isfinite(raw[wm])]
            num = raw[wm, np.isfinite(raw[wm])] @ w
            den = w.sum(0)
            keep = den > 0
            r = np.corrcoef(num[keep] / den[keep], direct[scale][wm, keep])[0, 1]
            reconstructed.append(
                {
                    "cell": cell,
                    "scale": scale,
                    "covered": int(keep.sum()),
                    "working_memory_r": r,
                }
            )
    table(colmeta, OUT / "columns.tsv")
    table(reconstructed, OUT / "soft_membership_check.tsv")
    save_json(published, OUT / "index.json")
    save_json(extras, OUT / "additional_atlas_hashes.json")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
