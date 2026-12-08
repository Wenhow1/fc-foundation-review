"""Compute aggregate checks for the three frequent ABCD row outliers."""
import argparse
import json
import xml.etree.ElementTree as ET

import numpy as np


ROI = (217, 120, 257)


def anatomy(shen_path, ho_path, xml_path):
    import nibabel as nib
    from nibabel.processing import resample_from_to

    shen = nib.load(shen_path)
    ho = nib.load(ho_path)
    parcels = np.asanyarray(shen.dataobj)
    native_grid = (shen.shape, shen.affine)
    aligned = np.asanyarray(resample_from_to(ho, native_grid, order=0).dataobj)
    labels = ET.parse(xml_path).findall(".//label")
    # FSL max-probability images have background 0; XML indices start at 0.
    ventricles = [int(e.attrib["index"]) + 1 for e in labels
                  if "lateral ventri" in e.text.lower()]  # XML also uses "ventrical"
    white = [int(e.attrib["index"]) + 1 for e in labels
             if "cerebral white matter" in e.text.lower()]
    if sorted(ventricles) != [3, 14] or sorted(white) != [1, 12]:
        raise ValueError("Unexpected Harvard-Oxford label definitions")

    result = {}
    for key in ROI:
        voxels = np.column_stack(np.where(parcels == key))
        mm = nib.affines.apply_affine(shen.affine, voxels)
        tissues = aligned[parcels == key]
        result[key] = dict(voxels=len(voxels), centroid_mm=mm.mean(axis=0).tolist(),
                           ventricle_voxels=int(np.isin(tissues, ventricles).sum()),
                           white_voxels=int(np.isin(tissues, white).sum()))
    return dict(native_mm=nib.affines.voxel_sizes(shen.affine).tolist(),
                ho_mm=nib.affines.voxel_sizes(ho.affine).tolist(), roi=result)


def connectivity(mat_path):
    import h5py

    n = 268
    u, v = np.triu_indices(n, 1)
    # Match the full-cohort audit: file order, Pearson r, strict upper triangle.
    row_global = []
    row_means = []
    row_excluded = []
    with h5py.File(mat_path, "r") as file:
        mat = file["fMRI"]
        if mat.shape != (9092, n, n):
            raise ValueError("Unexpected ABCD fMRI shape")
        for start in range(0, len(mat), 16):
            r = np.tanh(mat[start:start + 16]).astype(np.float64, copy=False)
            edges = r[:, u, v]
            if not np.isfinite(edges).all():
                raise ValueError("Missing non-diagonal edge")
            row_global.append(edges.mean(axis=1))
            rows, excluded = [], []
            for key in ROI:
                i = key - 1
                rows.append(r[:, i, np.arange(n) != i].mean(axis=1))
                excluded.append(edges[:, (u != i) & (v != i)].mean(axis=1))
            row_means.append(np.column_stack(rows))
            row_excluded.append(np.column_stack(excluded))
    global_r = np.concatenate(row_global)
    means = np.concatenate(row_means)
    others = np.concatenate(row_excluded)
    if not np.isfinite(means).all():
        raise ValueError("Missing ROI row mean")
    low, high = np.percentile(global_r, [25, 75])
    result = {}
    for col, key in enumerate(ROI):
        y = means[:, col]
        result[key] = dict(cor_global=float(np.corrcoef(global_r, y)[0, 1]),
                           cor_excluded=float(np.corrcoef(others[:, col], y)[0, 1]),
                           mean_low_quartile=float(y[global_r <= low].mean()),
                           mean_high_quartile=float(y[global_r >= high].mean()))
    return dict(n=len(global_r), edges=len(u), other_edges=len(u)-(n-1),
                lower_q=float(low), upper_q=float(high), n_low=int((global_r <= low).sum()),
                n_high=int((global_r >= high).sum()), roi=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="analysis", required=True)
    spatial = modes.add_parser("anatomy")
    spatial.add_argument("shen")
    spatial.add_argument("harvard_oxford")
    spatial.add_argument("label_xml")
    modes.add_parser("connectivity").add_argument("mat")
    args = parser.parse_args()
    if args.analysis == "anatomy":
        output = anatomy(args.shen, args.harvard_oxford, args.label_xml)
    else:
        output = connectivity(args.mat)
    print(json.dumps(output, indent=2, allow_nan=False))
