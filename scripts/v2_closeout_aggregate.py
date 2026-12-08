"""Aggregate paired validation errors and training logs; keep all participant vectors on the school server."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from v2_pretrain_preflight import T10, ensure, read


def save_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: ("NA" if v is None else v) for k, v in r.items()} for r in rows)


def compare(errors, rng):
    """Rows are persons, columns are v2, HCP-only, optional PCA, frozen baseline."""
    n = len(errors)
    draws = rng.integers(n, size=(10000, n))
    avg = errors.mean(axis=0)
    rates = 100 * (1 - avg[:-1] / avg[-1])
    res = dict(v2_E=rates[0], S2_E=rates[1], PCA_E=rates[2] if np.isfinite(rates[2]) else None)
    for a, b, label in [(0, 1, "v2_minus_S2"), (0, 2, "v2_minus_PCA"), (1, 2, "S2_minus_PCA")]:
        delta = errors[:, b] - errors[:, a]
        point = lo = hi = None
        if np.isfinite(delta).all():
            assert np.all(errors[:, -1] > 0)
            boot = 100 * delta[draws].mean(axis=1) / errors[:, -1][draws].mean(axis=1)
            point = 100 * delta.mean() / avg[-1]
            lo, hi = np.quantile(boot, [.025, .975])
        res.update({label: point, label + "_lo": lo, label + "_hi": hi})
    return res


def paired_tables(dest):
    signed = [r for r in ensure() if r["split"] == "validation"]
    ref = read(Path("private/v2_baselines.private.json"))
    published = read(Path("baselines.json"))
    keys = [(r["dataset"], r["id"], a) for r in signed for a in r["atlases"]]
    assert len(set(keys)) == len(keys) == len(ref) == 661
    base = np.array([ref["|".join(key)] for key in keys], dtype=float)
    sets = defaultdict(list)
    for i, (ds, _, atlas) in enumerate(keys):
        group = "HCP" if ds in {"HCP-Aging", "HCP-YA"} else "non-HCP"
        for name in ["cell/" + ds + "/" + atlas, "group/" + group, "group/all"]:
            sets[name].append(i)
        if np.isfinite(base[i, 1]):
            for name in [group, "all"]:
                sets["pca-eligible/" + name].append(i)
    receipt = read(dest / "score_receipt.json")
    rows = []
    for s in [11, 12, 13]:
        for ep in [10, 20]:
            vdir = Path(f"runs/s{s}")
            v = np.load(vdir / f"v2_{ep}.private.npy")
            t = np.load(dest / f"s{s}/v2_{ep}.private.npy")
            assert v.shape == t.shape == (len(keys),) and np.isfinite(v).all() and np.isfinite(t).all()
            errors = np.column_stack([v, t, base[:, 1], base[:, 0]])
            logged = read(vdir / "epochs.json")[ep-1]["v2"]
            scored = receipt["models"][f"{s}_{ep}"]["groups"]
            for name, indices in sets.items():
                by_person = defaultdict(list)
                for i in indices:
                    by_person[keys[i][:2]].append(i)
                person_errors = np.stack([errors[by_person[p]].mean(axis=0) for p in sorted(by_person)])
                res = compare(person_errors, np.random.default_rng(11))
                tag = "overall" if name == "group/all" else name
                if tag in logged:
                    np.testing.assert_allclose([res["v2_E"], res["S2_E"]], [logged[tag]["E"], scored[tag]["E"]], atol=1e-8, rtol=0)
                train = None
                if name.startswith("cell/"):
                    anchor = published[name[5:]]
                    train = anchor["train"]
                    assert len(by_person) == anchor["validation"]
                    np.testing.assert_allclose(person_errors[:, -1].mean(), anchor["mean_MSE"], rtol=1e-12)
                    if anchor["PCA_E"] is None:
                        assert res["PCA_E"] is None
                    else:
                        np.testing.assert_allclose(res["PCA_E"], anchor["PCA_E"], atol=1e-8, rtol=0)
                rows.append(dict(scope=name, epoch=ep, seed=s, train_cell=train, people=len(by_person), views=len(indices), **res))
    # Resample participants while keeping all three prespecified seeds together.
    means = []
    for ep in (10, 20):
        v = np.mean([np.load(Path(f"runs/s{s}/v2_{ep}.private.npy")) for s in (11,12,13)], axis=0)
        t = np.mean([np.load(dest/f"s{s}/v2_{ep}.private.npy") for s in (11,12,13)], axis=0)
        errors = np.column_stack([v, t, base[:, 1], base[:, 0]])
        for name, indices in sets.items():
            by_person = defaultdict(list)
            for i in indices:
                by_person[keys[i][:2]].append(i)
            person_errors = np.stack([errors[by_person[p]].mean(axis=0) for p in sorted(by_person)])
            res = compare(person_errors, np.random.default_rng(11))
            expected = np.mean([r["v2_minus_S2"] for r in rows if r["scope"]==name and r["epoch"]==ep])
            np.testing.assert_allclose(res["v2_minus_S2"], expected, rtol=0, atol=1e-9)
            means.append(dict(scope=name, epoch=ep, seeds=3, people=len(by_person), views=len(indices), **res))
    save_table(dest / "three_seed_mean.tsv", means)
    save_table(dest / "validation_pairs.tsv", rows)


def trace_tables(dest):
    curves, windows = [], []
    for s in [11, 12, 13]:
        vdir = Path(f"runs/s{s}")
        for arm, directory in [("v2", vdir), ("S2", T10 / "jobs" / f"S2_{s}")]:
            history = read(directory / "epochs.json")
            assert len(history) == 20
            for event in history:
                h = event["hcp"] if arm == "v2" else event
                diagnostics = {}
                for layer, (entropy, p95) in enumerate(h["attention_entropy_and_p95"], 1):
                    diagnostics[f"entropy_L{layer}"] = entropy
                    diagnostics[f"single95_L{layer}"] = p95
                ep = event["epoch"]
                curves.append(dict(arm=arm, seed=s, epoch=ep, updates=ep*(4113 if arm=="v2" else 1668),
                                   REST1=h["E"][0], REST2=h["E"][1], **diagnostics))
        logs = [x for ep in range(1, 21) for x in read(vdir / f"steps_{ep:02}.json")]
        for low, high in [(32405,32904),(32905,33360),(33361,33860),(33861,34360),(36518,37017),(40631,41130)]:
            w = [x for x in logs if low <= x["step"] <= high]
            losses = [x["loss"] for x in w]
            grads = [x["grad_norm"] for x in w]
            assert len(w) >= 8 and all(x["lr"] == .0005 for x in w)
            windows.append(dict(seed=s, start=low, end=high, sampled_steps=len(w),
                                loss_median=np.median(losses), loss_max=max(losses),
                                grad_median=np.median(grads), grad_max=max(grads),
                                above_clip=sum(x>1 for x in grads), lr=.0005))
    for point in curves:
        peers = [p["REST2"] for p in curves if (p["arm"],p["epoch"]) == (point["arm"],point["epoch"])]
        point["seed_range_pp"] = max(peers)-min(peers)
    save_table(dest / "epoch_curves.tsv", curves)
    save_table(dest / "dip_windows.tsv", windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trace_tables(args.output)
    paired_tables(args.output)
