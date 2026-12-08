"""ABIDE-I experiment B: both test views share the same original E20 H1 head."""
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
from pathlib import Path
import os
import time
import traceback
import warnings

import numpy as np
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import dev20_h1 as h

BASE = Path("/root/autodl-tmp/fc")
JOB = BASE / "runs/task6-dev20-full"
ATLAS = ("AAL116", "CC200")
MODES = (*ATLAS, "mean")
MANIFEST = "39d67d73e65ee2435d356da6d3f80b9f18a1892528d4dc830e501766ac528d66"
CHECKPOINT = "2d8ef0abf954a911e7f314de8dfff6c64157f13d51f32cad47faddcd954a4981"
BANK = "dd1d903ca01ea2a4856d2a3101c73d237c750ec6778f877dda0a208f52e16179"
SOURCES = "3c8d3c4a94aa2695825661a7feeb76abf1b86cf6603020e5a02db75d8a32300b"
LABELS = "c9e97f4bfb73718fe7709900f1937fa920c221ae391a3f6d6a989e60e407d2cc"
H1_SHA = "15534145539507fa43235e4a03ade5ce7e8f83547f114122ed93e307c8f56e97"


def verify(path, expected):
    h.check(h.digest(path.read_bytes()) == expected, f"Digest mismatch for {path.name}")


def inputs(smoke):
    verify(JOB / "manifest.json", MANIFEST)
    verify(Path(h.__file__), H1_SHA)
    binding = h.read(JOB / "feature-status/asd-binding.json")
    h.check(binding["checkpoint_sha256"] == CHECKPOINT and binding["config"]["arm"] == "full", "Encoder mismatch")
    _, roster = h.roster(JOB, "asd", False)
    labels = BASE / "runs/task30/private/asd.json"
    verify(labels, LABELS)
    group_info = {r["key"]: r for r in h.read(labels)}
    # The archived CC200 preparation uses the AAL966 matched FILE_ID ordering.
    source = BASE / "data/coordinate_v2_task17/revision-6ibr87eg/views.private.tsv"
    verify(source, SOURCES)
    locators = defaultdict(dict)
    people = {r["key"] for r in roster}
    with source.open() as f:
        for v in csv.DictReader(f, delimiter="\t"):
            key = v["dataset"] + "/" + v["person_id"]
            if key in people:
                h.check(v["atlas"] not in locators[key], "Duplicate source locator")
                locators[key][v["atlas"]] = (v["locator"], Path(v["path"]).name)
    included = []
    for i, r in enumerate(roster):
        key = r["key"]
        h.check(set(r["atlases"]) == set(locators[key]), "Roster and source atlas lists differ")
        if set(r["atlases"]) == set(ATLAS):
            a, b = (locators[key][atlas] for atlas in ATLAS)
            h.check(a[0] == b[0] and (a[1], b[1]) == ("FC.npy", "cc200_fc.npy"), "Unpaired sources")
            h.check(group_info[key]["y"] == r["y"], "Incorrect label")
            included.append(i)
    h.check(len(included) == 718, "Unexpected dual-view population")
    if smoke:
        cells = Counter()
        subset = []
        for i in included:
            cell = (roster[i]["fold"], roster[i]["y"])
            if cells[cell] < 2:
                subset.append(i)
                cells[cell] += 1
        included = subset
    # Hash the original unmodified development bank before selecting rows from it.
    full_x, full_owner, full_mask, bank = h.source_bank(JOB, roster)
    h.check(bank == BANK, "Original E20 feature bank changed")
    atlas_columns = [{a: j for j, a in zip(np.flatnonzero(full_owner == i), row["atlases"])} for i, row in enumerate(roster)]
    ix = [atlas_columns[i][a] for i in included for a in ATLAS]
    rows = [roster[i] for i in included]
    groups = np.array([group_info[r["key"]]["group"] for r in rows])
    return rows, groups, full_x[:, ix, :], full_mask[ix]


def fit_split(x, mask, owner, y, tr, ev, candidates):
    z, view_owner, valid, _ = h.transformed_views(x, owner, mask, tr, ev)
    values, who, weight = h.representations(z, view_owner, valid, "P")
    left, right, ti, ei = h.coordinates(values, who, weight, tr, ev)
    h.check(np.all(weight == 0.5) and np.array_equal(who[ei], np.repeat(ev, 2)) and
            np.array_equal(who[ti], np.repeat(tr, 2)), "Unexpected paired view layout")
    fits = {}
    for c in candidates:
        model = LogisticRegression(C=c, max_iter=2000, tol=1e-8, solver="lbfgs")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(left, y[who[ti]], sample_weight=weight[ti])
        fits[str(c)] = dict(train=model.predict_proba(left)[:, 1].reshape(-1, 2).tolist(),
                            eval=model.predict_proba(right)[:, 1].reshape(-1, 2).tolist(),
                            iterations=int(model.n_iter_[0]))
    return fits


def saved_split(out, tag, signature, x, mask, owner, y, tr, ev, candidates):
    file = out / "private" / (tag + ".json")
    meta = dict(signature=signature, train=tr.tolist(), eval=ev.tolist(), candidates=list(candidates))
    if file.exists():
        data = h.read(file)
        h.check(data["meta"] == meta, "Split cache mismatch")
        return data["fits"]
    result = fit_split(x, mask, owner, y, tr, ev, candidates)
    h.write(file, dict(meta=meta, fits=result))
    return result


def bootstrap(y, folds, groups, p):
    # The signed ABIDE-I roster supplies individual IDs as group keys. If richer family
    # metadata arrives, require a new signed roster and a versioned family-aware run.
    h.check(len(set(groups)) == len(y), "Family clusters present; use cluster bootstrap for this roster")
    rng = np.random.default_rng(11)
    auc = np.zeros((2001, 3))
    for fold in range(5):
        controls = np.flatnonzero((folds == fold) & (y == 0))
        cases = np.flatnonzero((folds == fold) & (y == 1))
        n, m = len(controls), len(cases)
        sampled = np.vstack([np.r_[controls, cases], np.column_stack([rng.choice(controls, (2000, n)),
                                                                      rng.choice(cases, (2000, m))])])
        for j in range(3):
            ranks = rankdata(p[sampled, j], axis=1)
            auc[:, j] += (ranks[:, n:].sum(axis=1) - m*(m+1)/2) / (n*m*5)
    return auc


def run(out, smoke):
    rows, groups, x, mask = inputs(smoke)
    ident = np.array([r["key"] for r in rows])
    y = np.array([r["y"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    owner = np.repeat(np.arange(len(y)), 2)
    p = np.full((len(y), 3), np.nan)
    metrics, endpoints, selection = [], [], []
    config = dict(checkpoint=CHECKPOINT, bank=BANK, manifest=MANIFEST, labels=LABELS, sources=SOURCES,
                  H1=H1_SHA, code=h.digest(Path(__file__).read_bytes()), smoke=smoke,
                  roster_sha=h.digest(h.serialize(ident.tolist())), threads=2,
                  numpy=np.__version__, sklearn=h.sklearn.__version__)
    signature = h.digest(h.serialize(config))
    h.write(out / "private/roster.json", dict(config=config, rows=rows, groups=groups.tolist()))
    for fold in range(5):
        tr = np.flatnonzero(folds != fold)
        te = np.flatnonzero(folds == fold)
        h.check(set(groups[tr]).isdisjoint(groups[te]), "Outer family leakage")
        inner = h.inner_partition(tr, y, groups)
        inner_auc = defaultdict(list)
        for split, (a, b) in enumerate(inner):
            fits = saved_split(out, f"fold{fold}-inner{split}", signature, x, mask, owner, y, a, b, h.CS)
            for c in h.CS:
                fit = fits[str(c)]
                for source, ix, val in (("inner_train", a, "train"), ("inner_validation", b, "eval")):
                    scores = h.metrics(y[ix], np.mean(fit[val], axis=1), .5)
                    endpoints.append(dict(fold=fold, split=split, C=c, source=source, n=len(ix),
                                          AUC=scores["AUC"], loss=scores["loss"], iterations=fit["iterations"]))
                    if source == "inner_validation":
                        inner_auc[c].append(scores["AUC"])
        means = [np.mean(inner_auc[c]) for c in h.CS]
        best = h.CS[int(np.argmax(means))]
        selection.extend(dict(fold=fold, C=c, inner_mean_AUC=float(m), chosen=c==best) for c,m in zip(h.CS,means))
        final = saved_split(out, f"fold{fold}-refit", signature, x, mask, owner, y, tr, te, [best])[str(best)]
        p[te,:2] = final["eval"]
        p[te,2] = p[te,:2].mean(axis=1)
        for source, ix, val in (("refit_train", tr, "train"), ("outer_test", te, "eval")):
            scores = h.metrics(y[ix], np.mean(final[val], axis=1), .5)
            endpoints.append(dict(fold=fold, split=-1, C=best, source=source, n=len(ix),
                                  AUC=scores["AUC"], loss=scores["loss"], iterations=final["iterations"]))
        for j, mode in enumerate(MODES):
            metrics.append(dict(fold=fold, mode=mode, C=best, **h.metrics(y[te],p[te,j],.5)))
        h.write(out / "status.json", dict(state="running", folds=fold+1, people=len(y), updated=time.time()))
    h.check(np.isfinite(p).all() and np.array_equal(p[:,2],p[:,:2].mean(axis=1)), "OOF incomplete")
    h.table(out / "private/predictions.csv", [dict(person=k,y=int(yy),fold=int(f),model=h.MODEL,
            p_AAL=a,p_CC=b,p_mean=m) for k,yy,f,(a,b,m) in zip(ident,y,folds,p)])
    h.table(out / "fold_metrics.csv", metrics)
    h.table(out / "endpoints.csv", endpoints)
    h.table(out / "selection.csv", selection)
    auc = bootstrap(y, folds, groups, p)
    arms = {}
    contrasts = {}
    for j,mode in enumerate(MODES):
        arm = [m for m in metrics if m["mode"] == mode]
        h.check(np.isclose(auc[0,j],np.mean([m["AUC"] for m in arm]),atol=1e-12,rtol=0), "AUC replay failed")
        arms[mode] = dict(AUC=float(auc[0,j]), ci95=np.quantile(auc[1:,j],[.025,.975]).tolist(),
                          ACC05=float(np.mean([m["ACC_05"] for m in arm])))
        if j==2:
            continue
        delta = auc[:,2]-auc[:,j]
        changes = {}
        for label,name in [(1,"cases"), (0,"controls")]:
            take = y==label
            was = (p[take,j] >= .5) == label
            now = (p[take,2] >= .5) == label
            changes[name] = dict(n=int(take.sum()), wrong_to_right=int((~was & now).sum()),
                                 right_to_wrong=int((was & ~now).sum()), stayed_right=int((was & now).sum()),
                                 stayed_wrong=int((~was & ~now).sum()))
        contrasts["mean_minus_"+mode] = dict(delta=float(delta[0]),ci95=np.quantile(delta[1:],[.025,.975]).tolist(),
                                              transitions05=changes)
    summary = dict(config=config,people=len(y),cases=int(y.sum()),controls=int((1-y).sum()),
                   matched_locator_pairs=len(y),known_group_clusters=len(set(groups)),arms=arms,
                   contrasts=contrasts,folds=metrics,seed_bootstrap=11,n_bootstrap=2000)
    h.write(out / "aggregate.json", summary)
    h.write(out / "status.json", dict(state="complete", folds=5, people=len(y), updated=time.time(),
                                      aggregate_sha256=h.digest((out/"aggregate.json").read_bytes())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    folder = JOB / "atlas-switch-b" / ("smoke" if args.smoke else "formal")
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            h.write(folder/"status.json",dict(state="starting",pid=os.getpid(),updated=time.time()))
            with threadpool_limits(limits=2):
                run(folder, args.smoke)
        except Exception:
            h.write(folder/"status.json",dict(state="failed",error=traceback.format_exc(),updated=time.time()))
            raise
