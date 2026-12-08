"""Tabulate CAB-NP membership of HCP Glasser379 rows 361–379 on the native voxel lattice."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np


REVISION = "e4ea9fd709ead8616843924b717c6abce62ea05c"
CAB_FILE = "CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_netassignments_LR.dlabel.nii"
GLASSER_FILE = "Q1-Q6_RelatedValidation210.CorticalAreas_dil_Final_Final_Areas_Group.32k_fs_LR.dlabel.nii"


def load_cifti(path):
    image = nib.load(path)
    labels, space = (image.header.get_axis(i) for i in range(2))
    values = np.asarray(image.dataobj)[0, space.volume_mask]
    assert np.isfinite(values).all() and np.array_equal(values, values.astype(int))
    coords = space.voxel[space.volume_mask]
    indices = np.ravel_multi_index(coords.T, space.volume_shape)
    assert len(np.unique(indices)) == len(indices)
    return labels.label[0], space, indices, values.astype(int)


def summarize(cab, glasser, reference_volume, rows, out):
    names, cab_space, cab_idx, cab_labels = load_cifti(cab)
    roi_names, roi_space, roi_idx, roi_labels = load_cifti(glasser)
    fs = nib.load(reference_volume)
    assert cab_space.volume_shape == roi_space.volume_shape == fs.shape
    np.testing.assert_array_equal(cab_space.affine, roi_space.affine)
    np.testing.assert_array_equal(roi_space.affine, fs.affine)
    assert set(names) == set(range(13))
    assert set(cab_labels).issubset(set(names))
    assert set(roi_labels) == set(range(361, 380))
    # Use voxel IJK on the shared affine rather than the vector position in either CIFTI.
    network_volume = np.zeros(fs.shape, dtype=np.int16)
    network_volume.flat[cab_idx] = cab_labels
    roi_volume = np.zeros(fs.shape, dtype=np.int16)
    roi_volume.flat[roi_idx] = roi_labels
    np.testing.assert_array_equal(roi_volume, np.asarray(fs.dataobj))
    with rows.open() as handle:
        order = {int(row["fc_row_1based"]): row for row in csv.DictReader(handle, delimiter="\t")}
    net_names = [names[i][0] for i in range(1, 13)]
    records = []
    for index in range(361, 380):
        row = order[index]
        key = int(row["atlas_label_key"])
        assert roi_names[key][0] == row["fc_label"]
        label_mask = roi_labels == key
        assert set(roi_space.name[roi_space.volume_mask][label_mask]) == {"CIFTI_STRUCTURE_" + row["fc_label"]}
        voxel_idx = roi_idx[label_mask]
        counts = np.bincount(network_volume.flat[voxel_idx], minlength=13)
        n = len(voxel_idx)
        assert n > 0 and counts.sum() == n
        result = {"hcp_row": index, "structure": row["fc_label"], "n_voxels": n,
                  "unassigned_voxels": int(counts[0]), "unassigned_fraction": counts[0]/n}
        result.update({label: count/n for label, count in zip(net_names, counts[1:])})
        records.append(result)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"cabnp_19_network_fractions.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    receipt = {
        "network_source": f"https://github.com/ColeLab/ColeAnticevicNetPartition/blob/{REVISION}/{CAB_FILE}",
        "glasser_source": "atlas_registry_20261110/official/HCP_Tijhuis2022/Glasser/" + GLASSER_FILE,
        "sha256": {label: hashlib.sha256(p.read_bytes()).hexdigest() for label,p in
                   [("network_cifti", cab), ("glasser_cifti", glasser), ("glasser_volume", reference_volume), ("hcp_row_table", rows)]},
        "denominator": "All Glasser structure voxels, including any missing or unassigned CAB-NP voxel",
        "resampling": "none; identical 2mm grids; CIFTI joined by voxel IJK; independently verified against FreeSurfer volume",
        "n_voxels": sum(r["n_voxels"] for r in records),
        "unassigned_voxels": sum(r["unassigned_voxels"] for r in records),
        "n_structures": len(records),
        "channels": {i: names[i][0] for i in range(1, 13)},
    }
    (out/"cabnp_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cab", "glasser", "reference_volume", "rows", "out"):
        p.add_argument(name, type=Path)
    summarize(**vars(p.parse_args()))
