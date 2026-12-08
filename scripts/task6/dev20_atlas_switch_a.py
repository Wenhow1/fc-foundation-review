"""Experiment A. Compare archived Clean/full and sameAtlas E20 with AAL-only H1."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import dev20_h1 as h1
import dev20_primary_diagnostic as primary

RUNS = primary.JOB.parent
SAME = RUNS / "task6-dev20-sameAtlas"
TRAIN = RUNS / "task6/train/design-region-v1/design-clean/sameAtlas-b16-w0.1"
OUT = RUNS / "task6-dev20-atlas-switch-a"
REFERENCE = primary.DEST / "asd"
SIGNED_H1 = "15534145539507fa43235e4a03ade5ce7e8f83547f114122ed93e307c8f56e97"
SIGNED_PRIMARY = "c70b7473e8fbdffc5d33af7ee6dd619c8081ed41a792b9516cc70682b088c475"
METRICS = ("AUC", "ACC_05", "SEN_05", "SPE_05", "BA_05", "loss")


def sha(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def update(state, **details):
    payload = dict(state=state, updated_utc=datetime.now(timezone.utc).isoformat(), **details)
    h1.write(OUT / "status.json", payload)
    print(payload, flush=True)


def fit_fold(x, owner, mask, y, ids, folds, fold):
    # Match the archived primary-only diagnostic, including pooled inner-OOF C selection.
    tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    groups = h1.inner_partition(tr, y, ids)
    oof = {c: np.full(len(y), np.nan) for c in h1.CS}
    traces = []
    weights = np.ones(len(y))
    for split, (a, b) in enumerate(groups + [(tr, te)]):
        z, owners, _, _ = h1.transformed_views(x, owner, mask, a, b)
        left, right, ia, ib = h1.coordinates(z.reshape(len(z), -1), owners, weights[owners], a, b)
        h1.check(np.array_equal(owners[ia], a) and np.array_equal(owners[ib], b), "Inconsistent H1 rows")
        if split == 3:
            best = max(h1.CS, key=lambda c: roc_auc_score(y[tr], oof[c][tr]))
            cut = h1.threshold(y[tr], oof[best][tr])
        for c in ([best] if split == 3 else h1.CS):
            model = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, tol=1e-8)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(left, y[a])
            prob = model.predict_proba(right)[:, 1]
            traces.append(dict(split=split, C=c, train=h1.metrics(y[a], model.predict_proba(left)[:, 1], .5),
                               assessment=h1.metrics(y[b], prob, .5), iterations=int(model.n_iter_[0])))
            if split < 3:
                oof[c][b] = prob
    return dict(model="sameAtlas_H1", seed=11, fold=fold, people=ids[te].tolist(), y=y[te].tolist(),
                p=prob.tolist(), traces=traces, inner_oof_best=h1.metrics(y[tr], oof[best][tr], cut),
                summary=dict(fold=fold, C=best, cut=cut, **h1.metrics(y[te], prob, cut)))


def paired(fold_pairs, n_boot=2000):
    rng = np.random.default_rng(11)
    seen = set()
    boot = np.zeros(n_boot)
    fold_rows = []
    counts = {"case": Counter(), "control": Counter()}
    for fold, (full, same) in enumerate(fold_pairs):
        ids = full["people"]
        h1.check(full["fold"] == same["fold"] == fold and ids == same["people"] and
                 len(ids) == len(set(ids)) and not seen.intersection(ids) and full["y"] == same["y"],
                 "Paired predictions or fold identity differs")
        seen.update(ids)
        y = np.array(full["y"])
        cases, controls = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        nc, nt = len(cases), len(controls)
        h1.check(nc > 0 and nt > 0 and nc + nt == len(ids), "Invalid fold classes")
        index = np.column_stack((rng.choice(controls, (n_boot, nt)), rng.choice(cases, (n_boot, nc))))
        pred = []
        report = dict(fold=fold, cases=nc, controls=nt)
        for arm, record, sign in (("full", full, 1), ("sameAtlas", same, -1)):
            p = np.array(record["p"])
            met = h1.metrics(y, p, record["summary"]["cut"])
            h1.check(all(abs(met[k] - record["summary"][k]) < 1e-12 for k in METRICS), "Metrics differ")
            ranks = rankdata(p[index], axis=1)
            boot += sign * (ranks[:, nt:].sum(axis=1) - nc * (nc + 1) / 2) / (nc * nt) / len(fold_pairs)
            pred.append((p >= .5) == y)
            report[arm] = {k: met[k] for k in METRICS}
            report[arm]["C"] = record["summary"]["C"]
        for group, loc in (("case", cases), ("control", controls)):
            for same_ok in (False, True):
                for full_ok in (False, True):
                    count = int(((pred[1][loc] == same_ok) & (pred[0][loc] == full_ok)).sum())
                    key = ("correct" if same_ok else "wrong") + "_to_" + ("correct" if full_ok else "wrong")
                    counts[group][key] += count
        report["delta_auc"] = report["full"]["AUC"] - report["sameAtlas"]["AUC"]
        fold_rows.append(report)
    mean = {arm: {k: float(np.mean([r[arm][k] for r in fold_rows])) for k in METRICS}
            for arm in ("full", "sameAtlas")}
    return dict(n=len(seen), per_fold=fold_rows, mean_of_folds=mean,
                delta_auc=mean["full"]["AUC"] - mean["sameAtlas"]["AUC"],
                delta_auc_ci95=np.quantile(boot, [.025, .975]).tolist(),
                changes_at_05_from_sameAtlas_to_full=counts, bootstrap_reps=n_boot, bootstrap_seed=11,
                bootstrap_unit="paired person, sampled within each outer fold and class; fixed fitted models",
                families="Source manifest validated group=person; no additional kinship information.")


def reference_records():
    h1.check(sha(Path(primary.__file__)) == SIGNED_PRIMARY and sha(Path(h1.__file__)) == SIGNED_H1,
             "Original primary readout implementation differs")
    h1.check(sha(primary.JOB / "manifest.json") == primary.MANIFEST, "Unexpected original manifest")
    expected = dict(atlas="AAL116", checkpoint=primary.CHECKPOINT, folds=5, manifest=primary.MANIFEST, n=757)
    h1.check(h1.read(REFERENCE / "done.json") == expected, "Original AAL-only reference not complete")
    _, rows = h1.roster(primary.JOB, "asd", False)
    original = []
    for fold in range(5):
        rec = h1.read(REFERENCE / "Clean_full_H1" / f"fold{fold}.private.json")
        subset = [r for r in rows if r["fold"] == fold]
        h1.check(rec["source_sha"] == SIGNED_PRIMARY and rec["model"] == "Clean_full_H1" and
                 rec["seed"] == 11 and rec["fold"] == fold and rec["people"] == [r["key"] for r in subset]
                 and rec["y"] == [r["y"] for r in subset], "Original result does not match ASD manifest")
        h1.check(abs(h1.metrics(np.array(rec["y"]), rec["p"], rec["summary"]["cut"])["AUC"]
                     - rec["summary"]["AUC"]) < 1e-12, "Archive AUC does not reproduce")
        original.append(rec)
    h1.check(len(rows) == 757 and all("AAL116" in r["atlases"] and r.get("group", r["key"]) == r["key"]
                                     for r in rows), "Unrecognized primary coverage or family grouping")
    return rows, original


def prereq():
    if not (TRAIN / "done.json").is_file():
        path = TRAIN / "progress.json"
        p = h1.read(path) if path.exists() else {}
        return "waiting_sameAtlas_E20", {k: p[k] for k in ("epoch", "updates") if k in p}
    status = SAME / "feature-status/asd-progress.json"
    p = h1.read(status) if status.exists() else {}
    if not (p.get("people") == p.get("selected_people") == 757 and
            p.get("views_written", 0) + p.get("views_reused", 0) == p.get("selected_views", -1)):
        return "waiting_existing_asd_features", {k: p[k] for k in ("people", "selected_people") if k in p}
    return None, {}


def run():
    rows, original = reference_records()
    while True:
        state, details = prereq()
        if not state:
            break
        update(state, **details)
        time.sleep(60)
    receipt = h1.read(TRAIN / "done.json")
    binding = h1.read(SAME / "feature-status/asd-binding.json")
    ck = sha(TRAIN / "epoch_020.pt")
    h1.check(receipt["epoch"] == 20 and receipt["updates"] == 4660 and
             receipt["config"] == binding["config"] and binding["checkpoint_sha256"] == ck and
             receipt["config"]["arm"] == "sameAtlas" and receipt["config"]["cohort"] == "design-clean"
             and receipt["config"]["seed"] == 11 and sha(SAME / "manifest.json") == primary.MANIFEST,
             "Incorrect sameAtlas E20 source")
    update("checking_AAL_features")
    only_aal = [dict(r, atlases=["AAL116"]) for r in rows]
    x, owner, mask, bank = h1.source_bank(SAME, only_aal)
    h1.check(np.array_equal(owner, np.arange(len(rows))), "Expected one AAL feature per person")
    y, ids, folds = (np.array([r[k] for r in rows]) for k in ("y", "key", "fold"))
    fingerprint = dict(manifest_sha256=primary.MANIFEST, full_checkpoint_sha256=primary.CHECKPOINT,
                       sameAtlas_checkpoint_sha256=ck, sameAtlas_AAL_bank_sha256=bank,
                       h1_sha256=SIGNED_H1, primary_sha256=SIGNED_PRIMARY, entry_sha256=sha(Path(__file__)))
    pairs = []
    for fold in range(5):
        update("fitting_sameAtlas_AAL_H1", outer_fold=fold, completed_folds=fold)
        path = OUT / "private" / f"fold{fold}.private.json"
        if not path.exists():
            value = fit_fold(x, owner, mask, y, ids, folds, fold)
            h1.write(path, dict(**value, binding=fingerprint))
        record = h1.read(path)
        h1.check(record["binding"] == fingerprint, "Fold cache from different protocol")
        pairs.append((original[fold], record))
    aggregate = paired(pairs)
    h1.check(aggregate["n"] == 757, "Incomplete paired predictions")
    h1.write(OUT / "aggregate.json", dict(**aggregate, binding=fingerprint))
    update("complete", n=757, completed_folds=5, aggregate_sha256=sha(OUT / "aggregate.json"))


def smoke():
    rows, original = reference_records()
    null = paired([(r, r) for r in original], 30)
    h1.check(null["delta_auc"] == 0 and np.allclose(null["delta_auc_ci95"], 0, atol=1e-12)
             and null["n"] == len(rows), "Paired-bootstrap null check failed")
    rng = np.random.default_rng(11)
    y = np.tile([0, 1, 0, 1], 5)
    n = len(y)
    folds = np.repeat(np.arange(5), 4)
    ids = np.array(["fixture-" + str(i) for i in range(n)])
    f = fit_fold(rng.normal(size=(2, n, 24)).astype("f4"), np.arange(n),
                 np.ones((n, 2), dtype=bool), y, ids, folds, 0)
    h1.check(f["people"] == ids[:4].tolist() and len(f["traces"]) == 28, "Nested H1 smoke failed")
    print("Five archived original folds verified, paired bootstrap and nested sameAtlas fitting smoke passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    os.umask(0o077)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.smoke:
            smoke()
        else:
            OUT.mkdir(exist_ok=True)
            with (OUT / "worker.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    run()
                except Exception as err:
                    update("failed", error=str(err))
                    raise
