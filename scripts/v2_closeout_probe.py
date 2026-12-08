"""Verify all reported ABIDE AUROCs against school-side OOF predictions, export aggregate rows."""
from pathlib import Path
import csv
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from gps_baseline_v1_probe import ATLASES, ARCH, cohort
from v2_pretrain_preflight import T10, V1, read


def verify(prediction, metrics, y, folds):
    oof = np.load(prediction, allow_pickle=False)
    assert oof.shape == y.shape and np.isfinite(oof).all()
    auc = [roc_auc_score(y[folds == k], oof[folds == k]) for k in range(5)]
    np.testing.assert_allclose(auc, metrics["by_fold"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.mean(auc), metrics["AUROC"], atol=1e-12, rtol=0)
    return np.mean(auc)


def main(dest):
    people, roster, _ = cohort(ARCH)
    assert len(people) == 436 and roster == read(ARCH/"result.json")["roster_sha256"]
    y, folds = [np.array([r[k] for r in people]) for k in ("y", "fold")]
    raw_ref = read(Path("../gps_capacity_sweep_20261117/results.json"))["raw_pearson_reference"]
    rows = []
    for atlas in ATLASES:
        ref = V1/"probe"/atlas/"raw_10"
        metric = read(ref/"real.json")
        assert metric["roster"] == roster
        raw = verify(ref/"oof.private.npy", metric, y, folds)
        assert abs(raw-raw_ref[atlas]) < 1e-12
        for s in (11,12,13):
            row = dict(atlas=atlas, seed=s, raw_pearson_r=raw)
            for name, p in [("task10_S2", T10/"jobs"/f"S2_{s}"/"probe_20"),
                            ("task18_v2", Path(f"runs/s{s}/probe20"))]:
                row[name] = verify(p/f"{atlas}_oof.private.npy", read(p/"abide.json")[atlas], y, folds)
            rows.append(row)
    with (dest/"abide.tsv").open("w",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
