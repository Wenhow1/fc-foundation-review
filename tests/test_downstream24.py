"""Regression checks for nested splits, signed public IDs and metric edge cases."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/downstream24"))
from cohorts import assign, check_folds, digest
from statistics24 import features, linear, metrics


class DownstreamProtocolTests(unittest.TestCase):
    def test_pooled_folds_preserve_separate_cohort_assignments(self):
        public = ROOT / "configs/downstream"
        freeze = json.loads((public / "freeze.json").read_text())
        for spec in freeze.values():
            if spec["status"] == "frozen":
                self.assertEqual(len(spec["files"]), 5)
        for k in range(5):
            def people(task):
                p = public / task / f"fold{k}.txt"
                self.assertEqual(digest(p), freeze[task]["files"][p.name])
                return set(p.read_text().splitlines())
            self.assertEqual(people("sz_pooled"), people("sz_cobre") | people("sz_ucla"))

    def test_related_people_stay_together_in_outer_and_inner_splits(self):
        rows = [dict(ds="HCP-YA", site=str(i % 2), y=i % 2, key=str(i), group=str(i // 3))
                for i in range(120)]
        outer = assign(rows, 5, 24)
        check_folds(rows, outer, False)
        for test in outer:
            train = [r for i, r in enumerate(rows) if i not in set(test)]
            inner = assign(train, 3, 25)
            check_folds(train, inner, False)
            held = {rows[i]["group"] for i in test}
            self.assertTrue(held.isdisjoint({r["group"] for r in train}))

    def test_test_values_do_not_change_fitted_features_or_tuning(self):
        rng = np.random.default_rng(24)
        x = rng.normal(size=(60, 12))
        y = np.arange(60) % 3
        tr, te = np.arange(48), np.arange(48, 60)
        inner = [(np.setdiff1d(tr, val), val) for val in np.array_split(tr, 3)]
        altered = x.copy()
        altered[te] *= 100
        for kernel in (True, False):
            a, _ = features(x, tr, te, kernel)
            b, _ = features(altered, tr, te, kernel)
            np.testing.assert_array_equal(a, b)
            for reg, labels in [(False, y), (True, x[:, 0])]:
                pred, params = linear(x, labels, tr, te, inner, reg, kernel)
                _, changed_params = linear(altered, labels, tr, te, inner, reg, kernel)
                self.assertEqual(params, changed_params)
                self.assertTrue(np.isfinite(list(metrics(labels[te], pred, reg).values())).all())

    def test_regression_constant_prediction_and_tied_auc(self):
        self.assertTrue(np.isnan(metrics(np.arange(3), np.ones(3), True)["Pearson_r"]))
        y = np.array([0, 1, 0, 1])
        s = np.array([0.2, 0.5, 0.5, 0.5])
        expected = (rankdata(s)[y == 1].sum() - 3) / 4
        self.assertAlmostEqual(metrics(y, np.stack((1-s, s), axis=1), False)["AUROC"], expected)
