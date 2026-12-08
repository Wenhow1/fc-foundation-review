"""Leave one atlas out for paired spatial/FC ridge probes. Only atlas-level summaries leave school."""

import fcntl, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve
from alignment import K, PR, ROOT, OUT, Frozen, vocab, head, unit, read, dump, table


def family(cell):
    atlas = cell.split("/")[1]
    for name in ["AAL116", "CC200", "Power264"]:
        if name in atlas:
            return name
    return atlas


def targets():
    import hashlib

    cache = PR / "region_targets"
    cache.mkdir(exist_ok=True)
    signature = {
        n: hashlib.sha256((PR / n).read_bytes()).hexdigest()
        for n in ["text_head.pt", "domain_snapshot.tsv"]
    }
    marker = cache / "ready.json"
    if marker.exists() and read(marker)["signature"] == signature:
        out = {}
        for c, n in read(marker)["cells"].items():
            with np.load(cache / n) as z:
                out[c] = (z["profile"], z["text"])
        return out
    t = vocab()
    concepts = t[(t.node_type == "concept") & ~t.constant_map].copy()
    d = pd.read_csv(PR / "domain_snapshot.tsv", sep="\t", keep_default_na=False)
    d = d[
        (d.status.isin(["新增已计算", "已有正式结果"]))
        & (d.low_sample.astype(str).str.lower() == "false")
        & (d.mapping_grade.isin(["同", "近"]))
    ].copy()
    d = d.loc[pd.to_numeric(d.voxel_pearson, errors="coerce") >= 0.30]
    cand = concepts.merge(d[["query", "voxel_pearson"]], on="query").sort_values(
        "term_id"
    )
    cand = cand.drop_duplicates("model_feature")
    assert len(cand) >= 5
    table(cand[["term_id", "query", "voxel_pearson"]], "descriptor_eligible")
    ids = cand.term_id.to_numpy()
    names = cand.title.to_numpy()
    targets = {}
    texts = {}
    index = read(K / "index.json")
    for cell, rec in index.items():
        if "/" not in cell:
            continue
        with np.load(K / rec["file"]) as z:
            Y = z["raw"][concepts.term_id].T.copy()
            norm = z["positive_l1"][ids].T
            sig = z["raw"][ids].T
            assert np.isfinite(Y).all()
            # Rank by relative positive weight, signed mean breaks ties at zero, ID is final tiebreaker.
            ix = np.stack([np.lexsort((ids, -a, -p))[:5] for p, a in zip(norm, sig)])
            texts[cell] = [
                "The five highest-ranked functional concepts for this brain region are "
                + ", ".join(names[g])
                + "."
                for g in ix
            ]
            targets[cell] = Y
    encoder = Frozen()
    sentences = sorted({s for sub in texts.values() for s in sub})
    e = encoder.encode(sentences)
    h = head(e.shape[1]).eval()
    h.load_state_dict(
        torch.load(PR / "text_head.pt", map_location="cpu", weights_only=True)
    )
    with torch.no_grad():
        emb = unit(h(torch.tensor(e)).numpy())
    lut = dict(zip(sentences, emb))
    # Keep actual descriptions and row/term axes reproducible on school.
    (PR / "region_sentences.json").write_text(json.dumps(texts, ensure_ascii=False))
    table(concepts[["term_id", "title"]], "profile_columns")
    out = {
        cell: (y, np.stack([lut[s] for s in texts[cell]]))
        for cell, y in targets.items()
    }
    paths = {}
    for c, (y, text) in out.items():
        n = c.replace("/", "__") + ".npz"
        tmp = cache / (n + ".partial.npz")
        np.savez_compressed(tmp, profile=y, text=text)
        tmp.replace(cache / n)
        paths[c] = n
    dump(marker, dict(signature=signature, cells=paths))
    return out


def probes(target, smoke):
    from collections import Counter

    idx = read(K / "index.json")
    cells = list(target)
    if smoke:
        cells = [
            c
            for c in cells
            if (PR / "means" / (c.replace("/", "__") + ".npz")).exists()
        ]
    groups = sorted({family(c) for c in cells})
    feat = {}
    assert len(groups) >= 2
    for c in cells:
        p = PR / "means" / (c.replace("/", "__") + ".npz")
        with np.load(p) as z:
            n = int(z["count"])
            coords = z["coords"]
            emb = z["total"] / n
            expected = read(ROOT / "b_smoke.json")["cells"][c]
            assert 0 < n <= expected
            if not smoke:
                assert n == expected
        tab = K.parents[1] / idx[c]["ledger"]
        coord_ref = pd.read_csv(tab, sep="\t")[["x_mm", "y_mm", "z_mm"]].to_numpy()
        np.testing.assert_allclose(coords * 100, coord_ref, atol=0.0052, rtol=0)
        assert len(coords) == len(target[c][0]) == len(emb)
        x, y, z = coords.T
        loc = np.column_stack([x, y, z, x * x, y * y, z * z, x * y, x * z, y * z])
        feat[c] = (loc, emb)
    result = []
    for held in groups:
        tr = [c for c in cells if family(c) != held]
        te = [c for c in cells if family(c) == held]
        counts = Counter(family(c) for c in tr)
        w = np.concatenate(
            [
                np.full(
                    len(feat[c][0]),
                    1 / (len(groups) - 1) / counts[family(c)] / len(feat[c][0]),
                )
                for c in tr
            ]
        )
        assert np.isclose(w.sum(), 1)
        train_blocks = []
        test_blocks = {c: [] for c in te}
        for block in (0, 1):
            x = np.vstack([feat[c][block] for c in tr])
            mu = w @ x
            sd = np.sqrt(w @ ((x - mu) ** 2)).clip(1e-6)
            scale = np.sqrt(x.shape[1]) * sd
            train_blocks.append((x - mu) / scale)
            for c in te:
                test_blocks[c].append((feat[c][block] - mu) / scale)
        for count, name in [(1, "MNI"), (2, "MNI_plus_V4")]:
            X = np.hstack(train_blocks[:count])
            gram = X.T @ (w[:, None] * X)
            for col, outcome in [(0, "functional_profile"), (1, "text_vector")]:
                Y = np.vstack([target[c][col] for c in tr])
                ym = w @ Y
                coef = solve(
                    gram + 0.01 * np.eye(gram.shape[0]),
                    X.T @ (w[:, None] * (Y - ym)),
                    assume_a="pos",
                )
                for c in te:
                    truth = target[c][col]
                    pred = np.hstack(test_blocks[c][:count]) @ coef + ym
                    denom = np.square(truth - ym).sum()
                    assert denom > 0 and np.isfinite(pred).all()
                    result.append(
                        dict(
                            atlas=held,
                            cell=c,
                            model=name,
                            outcome=outcome,
                            trainmean_R2=1 - np.square(pred - truth).sum() / denom,
                            mean_roi_cosine=float(
                                (unit(truth) * unit(pred)).sum(1).mean()
                            ),
                        )
                    )
        if smoke:
            break
    return pd.DataFrame(result)


def summarize(df):
    table(df, "roi_probe_cells")
    a = (
        df.groupby(["atlas", "model", "outcome"])[["trainmean_R2", "mean_roi_cosine"]]
        .mean()
        .reset_index()
    )
    table(a, "roi_probe_atlases")
    res = []
    for out in a.outcome.unique():
        for metric in ["trainmean_R2", "mean_roi_cosine"]:
            v = a[a.outcome == out].pivot(index="atlas", columns="model", values=metric)
            delta = (v.MNI_plus_V4 - v.MNI).to_numpy()
            rng = np.random.default_rng(36)
            se = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1)
            lo, hi = np.quantile(se, [0.025, 0.975])
            res.append(
                dict(
                    outcome=out,
                    metric=metric,
                    atlases=len(v),
                    MNI=v.MNI.mean(),
                    MNI_plus_V4=v.MNI_plus_V4.mean(),
                    difference=delta.mean(),
                    ci_low=lo,
                    ci_high=hi,
                )
            )
    table(res, "roi_probe_difference")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if "--smoke" in sys.argv:
        frame = probes(targets(), True)
        assert set(frame.model) == {"MNI", "MNI_plus_V4"} and set(frame.outcome) == {
            "functional_profile",
            "text_vector",
        }
        dump(
            ROOT / "b_probe_smoke.json",
            dict(
                n_rows=len(frame),
                actual_training_features=True,
                finite=bool(np.isfinite(frame.trainmean_R2).all()),
            ),
        )
        sys.exit(0)
    dump(ROOT / "b_probe_status.json", dict(phase="encoding_descriptions"))
    t = targets()
    dump(ROOT / "b_probe_status.json", dict(phase="leave_one_atlas_out"))
    summarize(probes(t, False))
    dump(ROOT / "b_probe_status.json", dict(phase="complete", cells=len(t)))
