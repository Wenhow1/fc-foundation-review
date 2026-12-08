"""Independently recompute fixed-threshold metrics from private paired outer predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

JOB = Path("/root/autodl-tmp/fc/runs/task6-design-gated-head-1203")
SOURCE = Path("/root/autodl-tmp/fc/runs/task6-dev20-full")
METRICS = ("AUC", "ACC_05", "SEN_05", "SPE_05")


def read(path):
    return json.loads(path.read_text())


def metrics(y, p):
    labels = np.asarray(y, dtype=int)
    pred = np.asarray(p, dtype=float)
    assert np.isfinite(pred).all() and ((0 <= pred) & (pred <= 1)).all()
    hard = pred >= 0.5
    return np.array([roc_auc_score(labels, pred), np.mean(labels == hard),
                     np.mean(hard[labels == 1]), np.mean(~hard[labels == 0])])


def audit(task):
    manifest = read(SOURCE / "manifest.json")["tasks"][task]
    folder = JOB / "train" / task
    complete = read(folder / "done.json")
    report = read(folder / "aggregate.json")
    assert complete["aggregate_sha256"] == hashlib.sha256((folder / "aggregate.json").read_bytes()).hexdigest()
    models = {"gated": [], "fullwidth_lr": []}
    seen = set()
    epochs = []
    rng = np.random.default_rng(11)
    bootstrap = np.zeros(2000)
    for fold in range(5):
        unit = folder / f"fold{fold}"
        new = read(unit / "refit/result.private.json")
        stored = new["evaluated"]
        old = read(SOURCE / "region-width-check" / task / f"fold{fold}.private.json")
        test_keys = [r["key"] for r in manifest if r["fold"] == fold]
        train_keys = {r["key"] for r in manifest if r["fold"] != fold}
        labels = [r["y"] for r in manifest if r["fold"] == fold]
        assert stored["person"] == test_keys == old["ids"] and stored["y"] == labels == old["y"]
        assert not set(test_keys) & seen
        seen.update(test_keys)
        best = []
        inner_seen = set()
        for inner in range(3):
            path = unit / f"inner{inner}"
            result = read(path / "result.private.json")
            tracks = read(path / "history.json")
            best.append(int(np.argmin([r["validation"]["loss"] for r in tracks]))+1)
            assert best[-1] == result["best_epoch"]
            fit = set(result["train"]["person"])
            test = set(result["evaluated"]["person"])
            assert not (test & fit or test & inner_seen or (fit | test) - train_keys)
            assert fit | test == train_keys
            inner_seen.update(test)
        assert inner_seen == train_keys
        choice = int(np.median(best))
        refit = read(unit / "refit/history.json")
        assert choice == len(refit) == new["best_epoch"]
        assert set(new["train"]["person"]) == train_keys and not any("validation" in row for row in refit)
        epochs.append(choice)
        regions = new["selected_roi_by_view"]
        assert [r["person"] for r in regions] == test_keys
        for r in regions:
            weights = np.asarray(r["weight"])
            ids = r["roi_id_1based"]
            assert len(weights) == len(set(ids)) and 1 <= min(ids) <= max(ids) <= 116
            assert np.isfinite(weights).all() and (weights >= 0).all() and abs(1 - weights.sum()) < 1e-6
        models["gated"].append(metrics(labels, stored["probability"]))
        models["fullwidth_lr"].append(metrics(labels, old["prob"]))
        # Same case/control draws for both models in each outer fold.
        y = np.array(labels)
        neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
        nn, np_ = len(neg), len(pos)
        neg_draw = rng.choice(nn, size=(2000, nn))
        pos_draw = rng.choice(np_, size=(2000, np_))
        index = np.column_stack((neg[neg_draw], pos[pos_draw]))
        neg_count = np.array([np.bincount(row, minlength=nn) for row in neg_draw])
        pos_count = np.array([np.bincount(row, minlength=np_) for row in pos_draw])
        for values, sign in ((stored["probability"], 1), (old["prob"], -1)):
            p = np.asarray(values)
            ranks = rankdata(p[index], axis=1)
            auc = (ranks[:, nn:].sum(1) - np_ * (np_+1)/2) / (nn*np_)
            # Independent case-control win counts handle repeated subjects and probability ties.
            delta = p[pos, None] - p[neg]
            wins = (delta > 0).astype(float) + .5*(delta == 0)
            crosscheck = ((pos_count @ wins) * neg_count).sum(1) / (nn*np_)
            np.testing.assert_allclose(auc, crosscheck, rtol=0, atol=1e-13)
            bootstrap += sign * auc / 5
    assert len(seen) == complete["n"] == len(manifest)
    models["paired_difference"] = np.asarray(models["gated"]) - models["fullwidth_lr"]
    for name, sig in models.items():
        for index, key in enumerate(METRICS):
            values = np.asarray(sig)[:, index]
            reference = report[name][key]
            np.testing.assert_allclose([values.mean(), values.std(ddof=1)], [reference["mean"],reference["fold_sd"]],
                                       atol=1e-12, rtol=0)
    paired_interval = dict(point=report["paired_difference"]["AUC"]["mean"],
                           percentile_95=np.quantile(bootstrap,[.025,.975]).tolist(),
                           replicates=2000, seed=11, sampling="people within original outer fold and true label",
                           fixed_fitted_models=True)
    return dict(**report, auc_paired_bootstrap=paired_interval, private_oof_replayed=len(seen), inner_splits_replayed=15,
                outer_refit_epochs=epochs, aggregate_sha256=complete["aggregate_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("asd","adhd","ucla"))
    args = parser.parse_args()
    print(json.dumps(audit(args.task),indent=2,allow_nan=False))
