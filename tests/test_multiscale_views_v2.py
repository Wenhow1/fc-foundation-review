"""Public-only Task 26 release checks. No FCs, training environment, or atlas downloads."""
import csv
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "reports"
REPORT = ROOT / "multiscale_views_v2"
MATRICES = REPORT / "matrices"


def rows(file):
    with (REPORT / file).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class MultiscaleRelease(unittest.TestCase):
    def test_training_view_receipt_is_bound_to_release(self):
        receipt = json.loads((REPORT / "readback.json").read_text())
        path = MATRICES / "index.json"
        self.assertEqual(receipt["matrix_index_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(set(receipt["cells"]), set(json.loads(path.read_text())))
        self.assertEqual(receipt["device"], "cpu")
        self.assertEqual(receipt["training_updates"], 0)
        self.assertEqual(receipt["input_output_invariance_checks"], 26 * 4)

    def test_matrices_and_projections(self):
        expected = json.loads((ROOT / "scale_sweep_v1/validation_baselines.json").read_text())
        cells = json.loads((MATRICES / "index.json").read_text())
        sizes = json.loads((MATRICES / "scales.json").read_text())
        self.assertEqual(set(cells), set(expected))
        groups = rows("parcel_groups.tsv")
        coverage = {(r["cell"], r["scale"]): r for r in rows("coverage.tsv") if r["tissue"] == "all"}
        for cell, entry in cells.items():
            path = MATRICES / entry["file"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"])
            with np.load(path, allow_pickle=False) as z:
                for key, width in sizes.items():
                    m, perm = z[key], z[key + "_perm"]
                    c = coverage[cell, key]
                    self.assertEqual(m.shape, (int(c["rows"]), width))
                    self.assertEqual(m.dtype, np.float32)
                    self.assertTrue(np.isfinite(m).all() and (m >= 0).all() and (m.sum(1) <= 1.000001).all())
                    self.assertEqual(int(m.any(1).sum()), int(c["covered"]))
                    np.testing.assert_array_equal(np.sort(perm), np.arange(len(m)))
                    np.testing.assert_array_equal(z[key + "_random"], m[perm])
                for key, source in [("GordonCommunity", "Gordon333"), ("Schaefer200Networks", "Schaefer200")]:
                    membership = z[source]
                    approx = np.zeros(z[key].shape)
                    for row in groups:
                        if row["scale"] == key and int(row["group"]):
                            approx[:, int(row["group"]) - 1] += membership[:, int(row["parcel"]) - 1]
                    np.testing.assert_allclose(approx, z[key], atol=1e-7, rtol=0)
                for k in (2, 3, 4):
                    np.testing.assert_allclose(z["TianS1"].sum(1), z[f"TianS{k}"].sum(1), atol=2e-7, rtol=0)


if __name__ == "__main__":
    unittest.main()
