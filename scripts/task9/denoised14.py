"""Task 14 CPU reconstruction, frozen-fold evaluation and REST2 fingerprinting."""

import fcntl
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

D = Path(__file__).resolve().parent
T = D.parent / "task7-stable"
sys.path.insert(0, str(D.parent / "task7-j"))
from native import V2, FormalBN, auc, f, fit, h, inputs, legacy, make_model, torch
from tg0 import boot, reference, tangent
from tg1_higham_audit import nearest_correlation
from hcp_coordinate_holdout import FAMILIES
import design_rest2_72 as rest_protocol

ROOT = D / "task14-r"
MODELS = ("B11", "C3", "C3ns-s11", "C2")
TASKS = ("asd", "adhd", "ucla")
PRIORITY = {"asd": ("CC200", "AAL116"), "adhd": ("Power264",), "ucla": ("Power264",)}
BASE = T / "train/design-region-v1/design-clean/stable/seed-11/tanh/full-b16-w0.1"
FLOOR = 1e-4


def put(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False))
    tmp.replace(path)


def model_path(tag):
    if tag == "B11":
        return BASE / "epoch_020.pt"
    if tag == "C3ns-s11":
        return D / "jobs" / tag / "train/epoch_020.pt"
    return D.parents[1] / "handoff/power-1205/volatile-eval" / (tag + ".pt")


@lru_cache(None)
def model(tag):
    if tag == "B11":
        net = FormalBN("full", "region")
    elif tag == "C3":
        net = make_model("pretrain-1L")
    else:
        net = V2("noSim")
        if tag == "C3ns-s11":
            net.layers = net.layers[:1]
            net.norms = net.norms[:1]
    checkpoint = torch.load(model_path(tag), map_location="cpu", mmap=True, weights_only=False)
    assert checkpoint["epoch"] == 20 and checkpoint["config"]["seed"] == 11
    net.load_state_dict(checkpoint["model"])
    return net.eval().requires_grad_(False)


@lru_cache(None)
def masks(n):
    ij = np.triu_indices(n, 1)
    count = len(ij[0])
    pairs = []
    rng = np.random.default_rng(1405 + n)
    for _ in range(4):
        selected = rng.permutation(count)
        for take in (selected[: count // 2], selected[count // 2 :]):
            hidden = torch.zeros(n, n, dtype=torch.bool)
            i, j = ij[0][take], ij[1][take]
            hidden[i, j] = hidden[j, i] = True
            pairs.append((take, hidden, torch.from_numpy(np.stack((i, j)))))
    assert np.all(np.bincount(np.concatenate([p[0] for p in pairs]), minlength=count) == 4)
    return ij, pairs


@torch.inference_mode()
def reconstruct(net, cell, fc, xyz):
    ij, pairs = masks(len(fc))
    values = np.zeros(len(ij[0]), dtype=np.float64)
    for indices, hidden, edges in pairs:
        graph = inputs(cell, fc, xyz, hidden, None, False)
        assert torch.count_nonzero(graph[1][hidden]) == 0
        z = net.encode([graph])[0]
        predictions = []
        for i, j in edges.split(2048, dim=1):
            left, right = z[i], z[j]
            pair = torch.cat((left + right, (left - right).abs(), left * right), dim=1)
            predictions.append(net.decoder(pair).reshape(-1))
        values[indices] += torch.cat(predictions).numpy()
    assert np.isfinite(values).all()
    return (values / 4).astype("float32")


def geodesic_input(upper, n):
    matrix = np.eye(n)
    ij = np.triu_indices(n, 1)
    matrix[ij] = upper
    matrix[ij[::-1]] = upper
    # A positive eigenvalue floor makes the full-rank logarithm well defined.
    eye = np.eye(n)
    if np.linalg.eigvalsh(matrix)[0] >= FLOOR:
        return matrix, 0.0
    projection, _ = nearest_correlation((matrix - FLOOR * eye) / (1 - FLOOR), 1e-8, 2000)
    projected = (1 - FLOOR) * projection + FLOOR * eye
    assert np.linalg.eigvalsh(projected)[0] >= FLOOR * .9
    return projected, float(np.linalg.norm(projected - matrix, ord="fro"))


def cache_path(tag, key):
    task, person, atlas = key
    if isinstance(person, str):
        person = str(person)
    digest = hashlib.sha256(repr((str(task), person, str(atlas))).encode()).hexdigest()
    return ROOT / "fc" / tag / (digest + ".npz")


def get_view(key):
    task, person, atlas = key
    if task == "rest":
        return REST_VIEWS[person, atlas]
    row = ROSTERS[task]["source"][person]
    name, fc, xyz = next(iter(legacy.e.w.views(dict(row, atlases=[atlas]), legacy.e.DATA, set())))
    assert name == atlas
    return row["dataset"] + "/" + name, fc, xyz


def compute(item):
    tag, key = item
    path = cache_path(tag, key)
    if path.is_file():
        return
    cell, fc, xyz = get_view(key)
    predicted = reconstruct(model(tag), cell, fc, xyz)
    raw = fc.numpy()[np.triu_indices(len(fc), 1)]
    kwargs = {}
    if key[0] != "rest":
        projected, change = geodesic_input(predicted, len(fc))
        kwargs.update(spd=projected, projection_change=change)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, raw=raw, reconstructed=predicted, **kwargs)
    tmp.replace(path)


def tangent_lr(cov, indices, y, site, fold):
    out = np.full(len(y), np.nan)
    logs = []
    where = {v: i for i, v in enumerate(indices)}
    available = np.zeros(len(y), dtype=bool)
    available[indices] = True
    for k in range(5):
        train = np.flatnonzero(fold != k)
        test = np.flatnonzero(fold == k)
        inner = {c: np.full(len(y), np.nan) for c in h.CS}
        for j, (a, b) in enumerate(h.inner_partition(train, y, KEYS) + [(train, test)]):
            a, b = a[available[a]], b[available[b]]
            ia, ib = [where[i] for i in a], [where[i] for i in b]
            if j == 3:
                best = max(h.CS, key=lambda c: auc(y[a], inner[c][a], site[a]))
            ref = reference(cov[ia])
            x, z = tangent(cov[ia], ref), tangent(cov[ib], ref)
            mu = x.mean(0)
            x, z = x - mu, z - mu
            gram, cross = x @ x.T, z @ x.T
            scale = gram.trace() / len(x)
            eig, u = np.linalg.eigh(gram / scale)
            good = eig > max(1, eig[-1]) * 1e-12
            root, u = np.sqrt(eig[good]), u[:, good]
            x, z = u * root, (cross / scale) @ u / root
            for c in ([best] if j == 3 else h.CS):
                lr = LogisticRegression(class_weight="balanced", solver="newton-cholesky", C=c,
                                        max_iter=2000, tol=1e-8).fit(x, y[a])
                p = lr.predict_proba(z)[:, 1]
                (out if j == 3 else inner[c])[b] = p
                logs.append(dict(fold=k, split=j, C=c, train=h.metrics(y[a], lr.predict_proba(x)[:, 1], .5),
                                 eval=h.metrics(y[b], p, .5)))
    return out, logs


def score(item):
    global KEYS
    tag, task = item
    dest = ROOT / "scores" / tag
    if (dest / (task + ".json")).is_file():
        return
    r = ROSTERS[task]
    base = r["base"]
    KEYS = np.array(base["keys"])
    y, fold, site = (np.array(base[t]) for t in ("y", "fold", "site"))
    features = ("raw", "reconstructed", "tangent") if tag == "B11" else ("reconstructed", "tangent")
    preds = {mode: np.full(len(y), np.nan) for mode in features}
    logs = {mode: {} for mode in features}
    changes = []
    for atlas in PRIORITY[task]:
        avail = np.array([atlas in r["source"][person]["atlases"] for person in KEYS])
        indices = np.flatnonzero(avail)
        source = [cache_path(tag, (task, KEYS[i], atlas)) for i in indices]
        data = {}
        for key in ("raw", "reconstructed", "spd", "projection_change"):
            arrays = []
            for path in source:
                with np.load(path, allow_pickle=False) as fobj:
                    arrays.append(fobj[key])
            data[key] = np.array(arrays)
        changes.extend(data["projection_change"])
        for mode in features:
            if mode == "tangent":
                p, review = tangent_lr(data["spd"], indices, y, site, fold)
            else:
                x = data[mode].astype(float)
                gram = np.zeros((len(y), len(y)))
                gram[np.ix_(indices, indices)] = x @ x.T
                p, _, review = fit(gram, y, site, fold, KEYS, KEYS, avail)
            match = avail & np.isnan(preds[mode])
            preds[mode][match] = p[match]
            logs[mode][atlas] = review
    assert all(np.isfinite(v).all() for v in preds.values())
    raw_path = ROOT / "scores/B11" / (task + ".private.json")
    raw = preds["raw"] if tag == "B11" else np.array(h.read(raw_path)["p"]["raw"])
    tg = h.read(D / "tg0-lw" / (task + ".private.json"))
    assert all(tg[k] == base[k] for k in ("keys", "fold", "y"))
    native = h.read(D / "eval" / tag / (task + ".private.json"))
    assert all(native[k] == base[k] for k in ("keys", "fold", "y", "site"))
    refs = {"Pearson": raw, "TG0-LW": np.array(tg["pred"]["b"]), "native": np.array(native["p"])}
    results = {label: boot(y, fold, site, [p, p]) for label, p in refs.items()}
    for mode, p in preds.items():
        results[mode] = {label: boot(y, fold, site, [p, ref]) for label, ref in refs.items()}
    put(dest / (task + ".private.json"), dict(keys=base["keys"], y=base["y"], fold=base["fold"],
                                             site=base["site"], p={k: v.tolist() for k, v in preds.items()}, logs=logs))
    put(dest / (task + ".json"), dict(n=len(y), scores=results,
                                     correction_quantiles=np.quantile(changes, [0, .5, .95, 1]).tolist()))


def rest_scores(tag):
    out = {}
    for feature in ("raw", "reconstructed"):
        atlas_scores = {}
        for atlas in sorted({atlas for _, atlas in REST_VIEWS}):
            chunks = [[], []]
            for side in (0, 1):
                for i in range(72):
                    with np.load(cache_path(tag, ("rest", (side, i), atlas)), allow_pickle=False) as data:
                        x = data[feature].astype(float)
                    x -= x.mean()
                    chunks[side].append(x / np.linalg.norm(x))
            gram = np.stack(chunks[0]) @ np.stack(chunks[1]).T
            assert np.isfinite(gram).all()

            def top1(matrix):
                wins = matrix == matrix.max(axis=1, keepdims=True)
                return float(np.mean(wins.diagonal() / wins.sum(axis=1)))

            atlas_scores[atlas] = [float(np.mean(gram.diagonal())), top1(gram), top1(gram.T)]
        out[feature] = dict(atlases=atlas_scores, macro=np.mean(list(atlas_scores.values()), axis=0).tolist())
    put(ROOT / "scores" / tag / "rest72.json", out)


def main():
    global ROSTERS, REST_VIEWS
    ROOT.mkdir(exist_ok=True)
    selection_lock = (ROOT / "run.lock").open("a")
    fcntl.flock(selection_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ROSTERS, REST_VIEWS = {}, {}
    for tag in MODELS:
        receipt = h.read(D / "eval" / tag / "complete.json")
        assert f.digest(model_path(tag)) == receipt["sha"]
    for task in TASKS:
        base = h.read(D / "eval/B11" / (task + ".private.json"))
        _, rows = h.roster(BASE / "development", task, False)
        sources, _ = f.approved_rows(BASE / "development", task)
        assert len(rows) == len(sources)
        ROSTERS[task] = dict(base=base, source={r["key"]: s for r, s in zip(rows, sources)})
        assert len(base["keys"]) == {"asd": 757, "adhd": 277, "ucla": 171}[task]
    a, b, coords, *_ = rest_protocol.inputs_and_reference(
        archive_root=T.parents[1] / "data", roster_root=T.parent / "task6/split-design")
    assert len(a) == len(b) == 72
    assert [r["subject_key"] for r in a] == [r["subject_key"] for r in b]
    for side, scans in enumerate((a, b)):
        for i, person in enumerate(scans):
            for view in person["views"]:
                fc = view["fc"]
                atlas = FAMILIES[len(fc)]
                REST_VIEWS[(side, i), atlas] = ("HCP-Aging/" + atlas, fc, coords[person["subject_key"][0], len(fc)]["true"])

    # Verify hidden-edge erasure on a real development input before launching the pool.
    test_person = ROSTERS["ucla"]["base"]["keys"][0]
    sample = ("ucla", test_person, "Power264")
    cell, fc, xyz = get_view(sample)
    _, pairs = masks(len(fc))
    _, hidden, _ = pairs[0]
    changed = fc.clone()
    changed[hidden] += .125
    aview, bview = (inputs(cell, x, xyz, hidden, None, False) for x in (fc, changed))
    assert torch.equal(aview[1], bview[1])
    assert all(torch.equal(getattr(aview[2], k), getattr(bview[2], k)) for k in ("x", "edge_index", "edge_attr"))
    if "--smoke" in sys.argv:
        for tag in MODELS:
            compute((tag, sample))
        put(ROOT / "smoke.json", dict(verified=True, models=list(MODELS), masked_edges=int(hidden.sum()) // 2))
        return

    keys = [(task, person, atlas) for task in TASKS for person in ROSTERS[task]["base"]["keys"]
            for atlas in PRIORITY[task] if atlas in ROSTERS[task]["source"][person]["atlases"]]
    rest_keys = [("rest", person, atlas) for person, atlas in REST_VIEWS]
    plan = [(tag, key) for tag in MODELS for key in keys + rest_keys]
    work = [(tag, key) for tag, key in plan if not cache_path(tag, key).is_file()]
    workers = int(os.environ.get("FC_TASK14_WORKERS", "18"))
    count = len(work)
    cached = len(plan) - count
    put(ROOT / "progress.json", dict(stage="reconstruction", current=cached, total=len(plan), workers=workers))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(compute, work, chunksize=4), 1):
            if i % 32 == 0 or i == count:
                put(ROOT / "progress.json", dict(stage="reconstruction", current=cached+i, total=len(plan), workers=workers))
    put(ROOT / "progress.json", dict(stage="readout", models=list(MODELS)))
    with ProcessPoolExecutor(max_workers=12) as pool:
        list(pool.map(score, [(MODELS[0], t) for t in TASKS]))
        list(pool.map(score, [(m, t) for m in MODELS[1:] for t in TASKS]))
        list(pool.map(rest_scores, MODELS))
    result = {m: {t: h.read(ROOT / "scores" / m / (t + ".json")) for t in (*TASKS, "rest72")} for m in MODELS}
    put(ROOT / "aggregate.json", result)
    put(ROOT / "progress.json", dict(stage="done", models=list(MODELS)))


if __name__ == "__main__":
    main()
