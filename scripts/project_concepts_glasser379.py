"""Extend eight verified Glasser360 projections with 19 HCP noncortical regions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
CONCEPTS = ("working_memory", "attention", "language", "vision", "inhibition",
            "valence", "social_cognition", "motor_execution")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, records[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def run(volume, row_table, out, ale_root):
    assert sha(volume) == "62361b4a73eacb2af498571b599ed85cc58ab5d68a4cf87b49dd497408923934"
    assert sha(row_table) == "cc8afde3f5a9d687c843c2143b84b81401b41db2151812ed45503c2e6299c8fe"
    atlas = nib.load(volume)
    labels = np.asarray(atlas.dataobj)
    assert set(np.unique(labels)) == {0, *range(361, 380)}
    hcp = rows(row_table)
    assert [int(r["fc_row_1based"]) for r in hcp] == list(range(1, 380))
    cortical_table = ROOT / "configs/glasser_cabnp/cortical_rows.tsv"
    assert sha(cortical_table) == json.loads((ROOT / "configs/working_memory/sources.json").read_text())["row_table"]
    cortical = sorted(rows(cortical_table), key=lambda r: int(r["HCP_row_1based"]))
    assert [r["ROI"] for r in cortical] == [r["fc_label"] for r in hcp[:360]]
    checked_table = REPORT / "sleuth_v0/eight_concepts/Glasser360_W.tsv"
    old = {r["ROI"]: r for r in rows(checked_table)}
    output_rows = []
    for i, r in enumerate(hcp, 1):
        roi = r["fc_label"]
        tissue = "cortex" if i <= 360 else "subcortex"
        if roi.startswith("CEREBELLUM_"):
            tissue = "cerebellum"
        elif roi == "BRAIN_STEM":
            tissue = "brainstem"
        output_rows.append({"HCP_row": i, "ROI": roi, "tissue": tissue})

    strata = np.array([r["tissue"] for r in output_rows])
    assert [sum(strata == t) for t in ("cortex", "subcortex", "cerebellum", "brainstem")] == [360, 16, 2, 1]
    details = []
    summary = []
    inputs = {}
    for concept in CONCEPTS:
        folder = REPORT / ("working_memory/v328" if concept == "working_memory" else f"sleuth_v0/{concept}")
        image_path = folder / f"{concept}_ALE_z.nii.gz"
        if not image_path.exists():
            source = "output_v328" if concept == "working_memory" else f"{concept}_v0"
            image_path = ale_root / source / image_path.name
        original_path = folder / "sleuth_W.tsv"
        original = {r["ROI"]: r for r in rows(original_path)}
        assert set(original) == set(old) and len(old) == 360
        img = nib.load(image_path)
        assert sha(image_path) == json.loads((folder / "sleuth_summary.json").read_text())["input_sha256"]
        assert img.shape == atlas.shape and np.array_equal(img.affine, atlas.affine)
        clipped = np.maximum(img.get_fdata(), 0)
        assert np.isfinite(clipped).all()
        means = []
        for r, outrow in zip(hcp, output_rows):
            roi = r["fc_label"]
            if outrow["tissue"] == "cortex":
                means.append(float(original[roi]["mean_positive_z"]))
            else:
                key = int(r["atlas_label_key"])
                assert key == outrow["HCP_row"]
                vals = clipped[labels == key]
                means.append(float(vals.mean()))
                details.append({"concept": concept, "HCP_row": key, "ROI": roi,
                                "n_template_voxels": len(vals), "n_positive_z": int(np.count_nonzero(vals)),
                                "mean_positive_z": means[-1]})
        means = np.asarray(means)
        w = means / means.sum()
        orig_w = np.array([float(old[r["ROI"]][concept]) for r in output_rows[:360]])
        np.testing.assert_allclose(w.sum(), 1, rtol=0, atol=1e-12)
        residual = w[:360] / w[:360].sum() - orig_w
        assert np.max(np.abs(residual)) < 1e-12
        for row, weight in zip(output_rows, w):
            row[concept] = float(weight)
        masses = {t: float(w[strata == t].sum()) for t in ("cortex", "subcortex", "cerebellum", "brainstem")}
        summary.append({"concept": concept, **masses, "all_19": float(w[360:].sum()),
                        "cortex_renormalized_max_abs_diff_vs_360": float(np.abs(residual).max())})
        inputs[concept] = {"ALE_z_sha256": sha(image_path), "original_region_means_sha256": sha(original_path)}
    out.mkdir(parents=True, exist_ok=True)
    save(out / "Glasser379_W.tsv", output_rows)
    save(out / "concept_weight_mass.tsv", summary)
    save(out / "concept_19_region_means.tsv", details)
    provenance = {"FreesurferSubcortex_sha256": sha(volume), "HCP_fc_row_table_sha256": sha(row_table),
                  "cortical_crosswalk_sha256": sha(cortical_table), "original_360_weights_sha256": sha(checked_table),
                  "inputs": inputs, "rule": "Preserve verified raw cortical means. For rows 361-379 average max(z,0) over all labeled template voxels on the native aligned grid, including zeros. Divide 379 region means by their sum."}
    (out / "concept_projection_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subcortical_volume", type=Path)
    parser.add_argument("hcp_row_table", type=Path)
    parser.add_argument("--out", type=Path, default=REPORT / "glasser379_prep")
    parser.add_argument("--ale-root", type=Path, default=ROOT.parent / "fc-working-memory")
    args = parser.parse_args()
    run(args.subcortical_volume, args.hcp_row_table, args.out, args.ale_root)
