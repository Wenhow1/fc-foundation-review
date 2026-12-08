"""On-server aggregate audit of the S45 final decision; no participant rows exported."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from materials import verify_bank


ROOT = Path("/root/autodl-tmp/fc/runs")
ARMS = ("X0", "K1", "K1P")
TASKS = ("asd", "adhd", "sz_cobre", "sz_ucla", "sz_pooled")
PAIRS = ((1, 0), (1, 2), (2, 0))


def boot_auc(y, groups, weights):
    """AUROC with integer bootstrap multiplicities and half credit for tied scores."""
    pos = np.bincount(groups[y == 1], weights=weights[y == 1], minlength=groups.max()+1)
    neg = np.bincount(groups[y == 0], weights=weights[y == 0], minlength=len(pos))
    return (pos @ (np.cumsum(neg) - .5*neg)) / (pos.sum()*neg.sum())


def sample(rng, y):
    while True:
        w = np.bincount(rng.choice(len(y), len(y), replace=True), minlength=len(y))
        if 0 < w @ y < len(y):
            return w


def interval(draws):
    return np.percentile(draws, [2.5, 97.5]).tolist()


def report():
    root = ROOT/"task39"
    material = verify_bank(root/"bank")
    decision = json.loads((root/"decision.json").read_text())
    data, metrics, fingerprints = {}, {}, {}
    for task in TASKS:
        preds = []
        fingerprints[task] = {}
        for arm in ARMS:
            folder = (ROOT/"task38" if arm == "X0" else root)/arm
            assert (folder/"evaluated.ok").is_file()
            p = folder/"probes"/(task+".private.npz")
            fingerprints[task][arm] = hashlib.sha256(p.read_bytes()).hexdigest()
            with np.load(p) as z:
                if not preds:
                    keys, y = z["keys"].copy(), z["y"].copy()
                    assert len(set(keys)) == len(keys) == len(y) and set(y) == {0, 1}
                np.testing.assert_array_equal(keys, z["keys"])
                np.testing.assert_array_equal(y, z["y"])
                pred = z["p"].copy()
                assert pred.shape == y.shape and np.all((0 <= pred) & (pred <= 1))
                preds.append(pred)
        auc = np.array([roc_auc_score(y, p) for p in preds])
        groups = [np.unique(p, return_inverse=True)[1] for p in preds]
        data[task] = (keys, y, groups)
        rng = np.random.default_rng(24)
        draws = []
        for _ in range(2000):
            w = sample(rng, y)
            draws.append([boot_auc(y, g, w) for g in groups])
        draws = np.array(draws)
        paired = {}
        for a,b in PAIRS:
            name = ARMS[a]+"_vs_"+ARMS[b]
            values = [float(auc[a]-auc[b]), *interval(draws[:,a]-draws[:,b])]
            if name in decision:
                np.testing.assert_allclose(values, decision[name]["AUROC"][task], atol=1e-12, rtol=0)
            paired[name] = values
        metrics[task] = dict(n=len(y), AUROC=dict(zip(ARMS,auc.tolist())), paired=paired)

    # Supplemental mean interval: reuse each source person's multiplicity in pooled SZ.
    keys = np.concatenate([data[t][0] for t in TASKS[2:4]])
    labels = np.concatenate([data[t][1] for t in TASKS[2:4]])
    loc = {k:i for i,k in enumerate(keys)}
    pk, py, _ = data["sz_pooled"]
    assert len(loc) == len(keys) == len(pk) and set(pk) == set(loc)
    order = [loc[k] for k in pk]
    np.testing.assert_array_equal(labels[order], py)
    rng = np.random.default_rng(24)
    draws = []
    for _ in range(2000):
        weights = [sample(rng, data[t][1]) for t in TASKS[:4]]
        weights.append(np.concatenate(weights[2:4])[order])
        draws.append(np.mean([[boot_auc(data[t][1], g, w) for g in data[t][2]]
                              for t,w in zip(TASKS,weights)],axis=0))
    draws = np.array(draws)
    means = {a:float(np.mean([metrics[t]["AUROC"][a] for t in TASKS])) for a in ARMS}
    differences = {ARMS[a]+"_vs_"+ARMS[b]:[means[ARMS[a]]-means[ARMS[b]], *interval(draws[:,a]-draws[:,b])]
                   for a,b in PAIRS}
    significant = [t for t in TASKS if metrics[t]["paired"]["K1_vs_X0"][1]>0]
    criteria = dict(mean_auroc=means["K1"]>=means["X0"], two_paired=len(significant)>=2,
                    rest2=decision["K1_vs_X0"]["REST2_pp"]>=-.5, permutation=means["K1"]>means["K1P"])
    assert criteria == decision["criteria"] and all(criteria.values())==decision["K1_supported"]
    return dict(release=material["release"],metrics=metrics,means=means,mean_differences=differences,
                rest2_delta_pp=decision["K1_vs_X0"]["REST2_pp"],significant_K1_vs_X0=significant,
                criteria=criteria,K1_supported=all(criteria.values()),prediction_file_sha256=fingerprints)


if __name__=="__main__":
    print(json.dumps(report(),indent=2,allow_nan=False))
