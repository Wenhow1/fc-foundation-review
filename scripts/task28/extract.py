"""Reconstruct ROI identity from each actual template and verify saved Pearson matrices."""
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from prepare import TASK


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def template(atlas):
    table = TASK / "code" / ("ABIDE_" + atlas + ".tsv")
    with table.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    roots = {row["support_path"] for row in rows}
    path = Path(roots.pop())
    if roots or path.parent != TASK.parent / "coordinates_templates_20261117":
        raise ValueError("atlas source mismatch")
    image = nib.load(path)
    volume = np.asanyarray(image.dataobj)
    keys = np.unique(volume[volume > 0])
    n = {"AAL116": 116, "CC200": 200}[atlas]
    if len(keys) != n or len(rows) != n:
        raise ValueError("atlas cardinality mismatch")
    for i, (key, row) in enumerate(zip(keys, rows), 1):
        if (i, int(key), f"label=={int(key)}") != (int(row["fc_row"]), int(row["label_key"]), row["support_selector"]):
            raise ValueError("row identity mismatch")
        coords = nib.affines.apply_affine(image.affine, np.argwhere(volume == key).mean(axis=0))
        np.testing.assert_allclose(coords, [float(row[a + "_mm"]) for a in "xyz"], rtol=0, atol=1e-5)
    return image, keys, dict(rows=n, ledger_sha256=digest(table), volume_sha256=digest(path))


def extract(bold, dest, atlas, tr):
    img = nib.load(bold)
    if len(img.shape) != 4 or img.shape[-1] * tr < 180:
        raise ValueError("insufficient BOLD duration")
    ref, keys, evidence = template(atlas)
    labels = np.asanyarray(resample_from_to(ref, (img.shape[:3], img.affine), order=0).dataobj)
    series = img.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(series).all():
        raise ValueError("nonfinite BOLD")
    means, coverage = [], []
    for key in keys:
        signals = series[labels == key]
        valid = np.ptp(signals, axis=1) > 0
        if not valid.any():
            raise ValueError(f"no variable voxels for ROI {int(key)}")
        coverage.append(int(valid.sum()))
        means.append(np.mean(signals[valid], axis=0, dtype=np.float64))
    ts = np.array(means)
    path_ts, path_fc = dest / (atlas + ".timeseries.npy"), dest / (atlas + ".fc.npy")
    np.save(path_ts, ts)
    fc = np.corrcoef(ts)
    if not np.isfinite(fc).all():
        raise ValueError("nonfinite FC")
    np.fill_diagonal(fc, 0)
    np.save(path_fc, fc.astype(np.float32))
    # Independent replay from the saved time series. Compare each off-diagonal row.
    data = np.load(path_ts)
    standardized = data - data.mean(axis=1, keepdims=True)
    standardized /= np.linalg.norm(standardized, axis=1, keepdims=True)
    rebuilt, saved = standardized @ standardized.T, np.load(path_fc)
    mask = ~np.eye(len(keys), dtype=bool)
    corr = [np.corrcoef(a, b)[0, 1] for a, b in zip(
        rebuilt[mask].reshape(len(keys), -1), saved[mask].reshape(len(keys), -1))]
    if not np.isfinite(corr).all() or np.median(corr) < .99:
        raise ValueError("per-person row median below rule A")
    return dict(**evidence, median_row_r=float(np.median(corr)),
                max_edge_error=float(np.max(np.abs(rebuilt[mask]-saved[mask]))),
                min_valid_voxels=min(coverage), frames=img.shape[-1],
                tr_seconds=tr, fc_sha256=digest(path_fc), ts_sha256=digest(path_ts))


def derivative(work):
    candidates = [p for p in (work / "out").rglob("*_desc-preproc_bold.nii.gz")
                  if "working" not in p.parts and "func" in p.parts and "space-" in p.name
                  and ("MNI" in p.name or "template" in p.name)]
    verified = []
    for p in candidates:
        side = p.with_name(p.name[:-7] + ".json")
        if not side.exists():
            continue
        meta = json.loads(side.read_text())
        provenance = str(meta.get("CpacProvenance", meta.get("C-PAC provenance", ""))).lower()
        if "nuisance_regression" in provenance and "nofilt" not in p.name.lower():
            verified.append(p)
    if len(verified) != 1:
        raise ValueError(f"expected one GSR/filtered MNI output with provenance, found {len(verified)}")
    return verified[0]
