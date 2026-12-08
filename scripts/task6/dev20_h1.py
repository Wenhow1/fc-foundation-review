"""Frozen V2 epoch-20 H1. All inputs and person-level outputs belong on the private host."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits


CS = tuple(10.0 ** e for e in range(-4, 5))
MODES = ("P", "R")
NREG, WIDTH, DIM = 116, 1024, 64
INNER_SEED, PCA_SEED = 25, 11
MODEL = "V2-full-2L-E20/AAL116-filled/H1"
if os.environ.get("FC_DEV20_VARIANT", "original-full") != "original-full":
    MODEL = "V2-" + os.environ["FC_DEV20_VARIANT"] + "-E20/AAL116-filled/H1"
if os.environ.get("FC_DEV20_VARIANT") == "abcd-budget4660":
    MODEL = "V2-abcd-budget4660/block20-not-roster-epoch/AAL116-filled/H1"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def serialize(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def write(path, obj):
    atomic(path, serialize(obj) + b"\n")


def table(path, rows):
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buf.getvalue().encode())


def roster(job, task, small):
    manifest = read(job / "manifest.json")
    check(manifest["version"] == 1 and manifest["development_sha256"], "Development roster receipt missing")
    rows = manifest["tasks"][task]
    check(len({r["key"] for r in rows}) == len(rows), "Repeated person in development roster")
    for r in rows:
        dataset, _, person = r["key"].partition("/")
        check(dataset and person and Path(dataset).name == dataset, "Invalid person key")
        check(r["y"] in (0, 1) and r["fold"] in range(5), "Invalid label or fold")
        check(r["atlases"] and len(set(r["atlases"])) == len(r["atlases"]), "Invalid atlas list")
        check(all(a and Path(a).name == a for a in r["atlases"]), "Invalid atlas name")
        site = str(r.get("site", "")).upper()
        forbidden = {"asd": {"UM_1", "YALE", "BNI_1", "EMC_1"},
                     "adhd": {"OHSU", "NI"}, "ucla": {"COBRE"}}[task]
        check(site not in forbidden and dataset.upper() != "COBRE", "Sealed site in development manifest")
    group_folds = {}
    for r in rows:
        group = r.get("group") or r["key"]
        check(group_folds.setdefault(group, r["fold"]) == r["fold"], "One group occurs in multiple outer folds")
    for fold in range(5):
        for y in (0, 1):
            check(sum(r["fold"] == fold and r["y"] == y for r in rows) >= 2, "Undersized fold stratum")
    if small:
        chosen = set()
        for fold in range(5):
            for y in (0, 1):
                choices = sorted(r["key"] for r in rows if r["fold"] == fold and r["y"] == y)
                chosen.update(choices[:2])
        rows = [r for r in rows if r["key"] in chosen]
    return manifest, rows


def source_bank(job, rows):
    """Validate and hash each frozen representation; transpose once for contiguous region access."""
    sources, owners, support, masks = [], [], [], {}
    signature = hashlib.sha256()
    for i, r in enumerate(rows):
        stem = digest(r["key"].encode())
        ds = r["key"].split("/", 1)[0]
        for atlas in r["atlases"]:
            cell = ds + "__" + atlas
            if cell not in masks:
                mask = np.load(job / "coverage" / (cell + ".npy"), allow_pickle=False)
                check(mask.shape == (NREG,) and np.isin(mask, (0, 1)).all(), "Invalid regional coverage")
                masks[cell] = mask.astype(bool)
                signature.update(serialize([cell, masks[cell].astype(int).tolist()]))
            sources.append(job / "features" / (stem + "__" + atlas + ".npy"))
            owners.append(i)
            support.append(masks[cell])
    x = np.empty((NREG, len(sources), WIDTH), dtype=np.float32)
    for i, path in enumerate(sources):
        a = np.load(path, allow_pickle=False)
        check(a.shape == (NREG, WIDTH) and a.dtype == np.float32 and np.isfinite(a).all(),
              "Invalid frozen encoder feature")
        check(not np.any(a[~support[i]]), "Unsupported region contains nonzero features")
        x[:, i] = a
        signature.update(digest(a.tobytes()).encode())
    return x, np.asarray(owners), np.stack(support), signature.hexdigest()


def inner_partition(tr, y, groups):
    repeated = len(set(groups[tr])) != len(tr)
    if repeated:
        split = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=INNER_SEED)
        iterator = split.split(tr, y[tr], groups[tr])
    else:
        split = StratifiedKFold(n_splits=3, shuffle=True, random_state=INNER_SEED)
        iterator = split.split(tr, y[tr])
    parts = [(tr[a], tr[b]) for a, b in iterator]
    for a, b in parts:
        check(not set(groups[a]).intersection(groups[b]), "Inner group leak")
        check(len(set(y[a])) == len(set(y[b])) == 2, "One-class inner split")
    check(sorted(np.concatenate([b for _, b in parts])) == sorted(tr), "Incorrect OOF partition")
    return parts


def transformed_views(x, owner, support, tr, ev):
    """Fit one PCA per region on supported training views only, then project both partitions."""
    view = np.flatnonzero(np.isin(owner, np.r_[tr, ev]))
    in_train = np.isin(owner[view], tr)
    projected = np.zeros((len(view), NREG, DIM), dtype=np.float32)
    supported = support[view]
    ranks = []
    for region, region_bank in enumerate(x):
        good = supported[:, region]
        fit_rows = view[in_train & good]
        rank = min(DIM, len(fit_rows) - 1)
        ranks.append(max(rank, 0))
        if rank <= 0:
            continue
        train = region_bank[fit_rows]
        if rank == len(fit_rows) - 1 and len(fit_rows) <= DIM + 1:
            # Exact compact SVD avoids randomized iteration overhead on small folds.
            pca = PCA(n_components=rank, svd_solver="full")
        else:
            pca = PCA(n_components=rank, svd_solver="randomized", random_state=PCA_SEED,
                      iterated_power=4)
        pca.fit(train)
        projected[good, region, :rank] = pca.transform(region_bank[view[good]])
    check(np.isfinite(projected).all(), "Nonfinite projected features")
    return projected, owner[view], supported, ranks


def representations(z, owners, support, mode):
    unique, start, count = np.unique(owners, return_index=True, return_counts=True)
    if mode == "P":
        return z.reshape(len(z), -1), owners, np.repeat(1.0 / count, count)
    sums = np.add.reduceat(z, start, axis=0)
    coverage = np.add.reduceat(support.astype(np.int32), start, axis=0)
    sums /= np.maximum(coverage[:, :, None], 1)
    return sums.reshape(len(unique), -1), unique, np.ones(len(unique))


def coordinates(values, owners, weights, tr, ev):
    """Train-only centering and single RMS feature-norm normalization, then exact linear Gram coordinates."""
    ti = np.flatnonzero(np.isin(owners, tr))
    ei = np.flatnonzero(np.isin(owners, ev))
    a = values[ti].astype(np.float64)
    b = values[ei].astype(np.float64)
    mean = np.average(a, weights=weights[ti], axis=0)
    a -= mean
    b -= mean
    scale = max(float(np.average(np.einsum("ij,ij->i", a, a), weights=weights[ti])), 1e-12)
    gram = (a @ a.T) / scale
    cross = (b @ a.T) / scale
    eig, u = np.linalg.eigh(gram)
    keep = eig > max(1.0, eig[-1]) * 1e-12
    if not keep.any():
        return np.zeros((len(a), 1)), np.zeros((len(b), 1)), ti, ei
    root = np.sqrt(eig[keep])
    u = u[:, keep]
    return u * root, (cross @ u) / root, ti, ei


def average_person(prob, owners, target):
    sums = np.bincount(owners, weights=prob)
    return sums[target] / np.bincount(owners)[target]


def fit_split(x, owner, support, y, tr, ev, candidates):
    z, ids, mask, ranks = transformed_views(x, owner, support, tr, ev)
    result = {}
    for mode in MODES:
        values, owners, weights = representations(z, ids, mask, mode)
        a, b, ti, ei = coordinates(values, owners, weights, tr, ev)
        scores = {}
        for c in candidates[mode]:
            m = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, tol=1e-8)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                m.fit(a, y[owners[ti]], sample_weight=weights[ti])
            train = average_person(m.predict_proba(a)[:, 1], owners[ti], tr)
            valid = average_person(m.predict_proba(b)[:, 1], owners[ei], ev)
            scores[str(c)] = {"train": train.tolist(), "eval": valid.tolist(), "iterations": int(m.n_iter_[0])}
        result[mode] = scores
    return dict(scores=result, pca_rank_by_region=ranks, train=tr.tolist(), eval=ev.tolist())


def threshold(y, p):
    # Include all-negative operating point with a finite reproducible cutoff even for saturated scores.
    fpr, tpr, cuts = roc_curve(y, p, drop_intermediate=False)
    i = int(np.argmax(tpr - fpr))
    if i == 0:
        return float(np.nextafter(np.max(p), np.inf))
    return float(cuts[i])


def metrics(y, p, cut):
    p = np.asarray(p, dtype=np.float64)
    check(p.shape == y.shape and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid predictions")
    eps = np.finfo(np.float64).eps
    bounded = np.clip(p, eps, 1 - eps)
    result = dict(n=len(y), cases=int(y.sum()), controls=int(len(y)-y.sum()),
                  AUC=float(roc_auc_score(y, p)),
                  loss=float(-np.mean(np.where(y == 1, np.log(bounded), np.log1p(-bounded)))))
    for label, t in (("05", 0.5), ("youden", cut)):
        h = p >= t
        sen = float(h[y == 1].mean())
        spe = float((~h[y == 0]).mean())
        result.update({f"ACC_{label}": float((h == y).mean()), f"SEN_{label}": sen,
                       f"SPE_{label}": spe, f"BA_{label}": (sen + spe) / 2})
    return result


def cached_split(folder, tag, x, owner, support, y, tr, ev, candidates, fingerprint):
    p = folder / (tag + ".json")
    if p.exists():
        record = read(p)
        check(record["fingerprint"] == fingerprint and record["train"] == tr.tolist() and
              record["eval"] == ev.tolist() and all(
                  set(record["scores"][mode]) == {str(c) for c in candidates[mode]} for mode in MODES),
              "Fit cache does not match current input")
        return record
    t = time.monotonic()
    record = fit_split(x, owner, support, y, tr, ev, candidates)
    record.update(fingerprint=fingerprint, seconds=time.monotonic() - t)
    write(p, record)
    print(f"{tag} saved in {record['seconds']:.1f}s", flush=True)
    return record


def run(job, task, small, out, manifest, rows, threads):
    private = out / "private"
    private.mkdir(parents=True, exist_ok=True)
    x, owner, support, bank_hash = source_bank(job, rows)
    y = np.array([r["y"] for r in rows])
    groups = np.asarray([r.get("group") or r["key"] for r in rows])
    folds = np.asarray([r["fold"] for r in rows])
    signature = dict(model=MODEL, task=task, smoke=small, development_sha256=manifest["development_sha256"],
                     manifest_sha256=digest((job / "manifest.json").read_bytes()), bank_sha256=bank_hash,
                     script_sha256=digest(Path(__file__).read_bytes()), sklearn=sklearn.__version__,
                     numpy=np.__version__, blas_threads=threads, PCA_seed=PCA_SEED, inner_seed=INNER_SEED,
                     n_people=len(y), n_views=len(owner), C_grid=CS, pca_dim=DIM)
    fingerprint = digest(serialize(signature))
    receipt = private / "receipt.json"
    if receipt.exists():
        check(read(receipt)["fingerprint"] == fingerprint, "Input or implementation changed; choose a fresh job directory")
    write(receipt, dict(**signature, fingerprint=fingerprint, keys=[r["key"] for r in rows]))
    outer, losses, people, tuning = [], [], [], []
    for fold in range(5):
        tr = np.flatnonzero(folds != fold)
        te = np.flatnonzero(folds == fold)
        oof = {m: {c: np.full(len(y), np.nan) for c in CS} for m in MODES}
        inner_records = []
        for i, (a, b) in enumerate(inner_partition(tr, y, groups)):
            record = cached_split(private, f"fold{fold}-inner{i}", x, owner, support, y, a, b,
                                  dict.fromkeys(MODES, CS), fingerprint)
            inner_records.append(record)
            for m in MODES:
                for c in CS:
                    oof[m][c][b] = record["scores"][m][str(c)]["eval"]
        selected = {}
        for m in MODES:
            aucs = [float(roc_auc_score(y[tr], oof[m][c][tr])) for c in CS]
            best = CS[int(np.argmax(aucs))]
            selected[m] = [best]
            tuning.extend(dict(task=task, fusion=m, fold=fold, C=c, inner_OOF_AUC=auc, selected=int(c == best))
                          for c, auc in zip(CS, aucs))
        final = cached_split(private, f"fold{fold}-refit", x, owner, support, y, tr, te, selected, fingerprint)
        for m, (c,) in selected.items():
            inner = oof[m][c][tr]
            cut = threshold(y[tr], inner)
            score = final["scores"][m][str(c)]
            base = dict(model=MODEL, task=task, fusion=m, fold=fold, seed=PCA_SEED, C=c, train_youden=cut)
            outer.append(dict(**base, **metrics(y[te], score["eval"], cut)))
            groups_pred = [("outer_train_in_sample", tr, score["train"], -1, score["iterations"]),
                           ("outer_test", te, score["eval"], -1, score["iterations"]),
                           ("inner_validation_OOF", tr, inner, -1, None)]
            for i, rec in enumerate(inner_records):
                p = rec["scores"][m][str(c)]
                groups_pred.extend([("inner_train_in_sample", np.asarray(rec["train"]), p["train"], i, p["iterations"]),
                                    ("inner_validation", np.asarray(rec["eval"]), p["eval"], i, p["iterations"])])
            for source, ids, probs, inner_fold, step in groups_pred:
                summary = metrics(y[ids], probs, cut)
                losses.append(dict(**base, source=source, inner_fold=inner_fold, stage="fit_endpoint",
                                   solver_iterations=step, n=len(ids), AUC=summary["AUC"], loss=summary["loss"]))
                for j, prob in zip(ids, probs):
                    people.append(dict(**base, source=source, inner_fold=inner_fold, person=rows[j]["key"],
                                       y=int(y[j]), probability=float(prob)))
    for m in MODES:
        held = [r["person"] for r in people if r["fusion"] == m and r["source"] == "outer_test"]
        check(len(held) == len(set(held)) == len(rows), "Each person must have exactly one held-out prediction")
    table(private / "predictions.csv", people)
    table(out / "fold_metrics.csv", outer)
    table(out / "losses.csv", losses)
    table(out / "C_selection.csv", tuning)
    aggregate = []
    for m in MODES:
        records = [r for r in outer if r["fusion"] == m]
        stats = {}
        for k in ("AUC", "loss", "ACC_05", "SEN_05", "SPE_05", "BA_05",
                  "ACC_youden", "SEN_youden", "SPE_youden", "BA_youden"):
            vals = [r[k] for r in records]
            stats[k + "_mean"] = float(np.mean(vals))
            stats[k + "_sd"] = float(np.std(vals, ddof=1))
        aggregate.append(dict(model=MODEL, task=task, fusion=m, n=len(y), cases=int(y.sum()),
                              folds=5, seed=PCA_SEED, **stats))
    table(out / "aggregate.csv", aggregate)
    write(out / "done.json", dict(**signature, fingerprint=fingerprint,
                                  aggregate_sha256=digest((out / "aggregate.csv").read_bytes())))
    print(f"{task}: {len(y)} people, five outer folds, P/R complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--task", required=True, choices=("asd", "adhd", "ucla"))
    parser.add_argument("--smoke", action="store_true", help="20 development people, full nested protocol")
    parser.add_argument("--smoke-keys", type=Path, help="Write the private smoke people list and exit")
    parser.add_argument("--threads", type=int, default=2, help="BLAS threads per evaluation process")
    args = parser.parse_args()
    check(args.threads > 0, "Invalid CPU thread count")
    os.umask(0o077)
    manifest, rows = roster(args.job, args.task, args.smoke or args.smoke_keys is not None)
    if args.smoke_keys is not None:
        write(args.smoke_keys, [r["key"] for r in rows])
        return
    out = args.job / ("smoke-results" if args.smoke else "results") / args.task
    out.mkdir(parents=True, exist_ok=True)
    with (out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with threadpool_limits(limits=args.threads):
            run(args.job, args.task, args.smoke, out, manifest, rows, args.threads)


if __name__ == "__main__":
    main()
