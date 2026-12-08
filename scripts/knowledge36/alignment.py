"""Frozen biomedical sentences, grouped out-of-fold contrastive retrieval and independent ALE queries."""

import hashlib
import json
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from scipy.ndimage import map_coordinates

ROOT = Path.cwd()
BASE = ROOT.parent
K = BASE / "task25_knowledge/repo/reports/knowledge_w_v0"
OUT = ROOT / "aggregate"
PR = ROOT / "private"
SEED = 36


def dump(path, record):
    p = path.with_suffix(".tmp")
    p.write_text(json.dumps(record, indent=2, allow_nan=False))
    p.replace(path)


def table(rows, name):
    p = OUT / (name + ".tmp")
    pd.DataFrame(rows).to_csv(p, sep="\t", index=False, na_rep="NA")
    p.replace(OUT / (name + ".tsv"))


def read(p):
    return json.loads(p.read_text())


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def vocab():
    t = pd.read_csv(K / "terms.tsv", sep="\t")
    ds = pd.read_csv(K / "definitions.tsv", sep="\t").dropna(subset=["definition"])
    defs = ds.groupby("term_id").definition.agg(lambda v: " ".join(dict.fromkeys(v)))
    t = t[t.term_id.isin(defs.index)].copy().reset_index(drop=True)
    t["definition"] = t.term_id.map(defs)
    assert len(t) == 584 and (t.node_type == "concept").sum() == 574
    return t


class Frozen:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        meta = read(ROOT / "model_verified.json")
        assert meta["revision"] == "b79526d6ef3645e0df4530322e266f24c829f5ef"
        self.tok = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True)
        self.net = (
            AutoModel.from_pretrained(ROOT / "model", local_files_only=True)
            .eval()
            .requires_grad_(False)
        )
        assert read(ROOT / "model/1_Pooling/config.json")["pooling_mode_mean_tokens"]
        self.cache = {}

    @torch.inference_mode()
    def encode(self, texts):
        missing = list(dict.fromkeys(s for s in texts if s not in self.cache))
        for i in range(0, len(missing), 12):
            batch = missing[i : i + 12]
            toks = self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            hid = self.net(**toks).last_hidden_state
            mask = toks.attention_mask.unsqueeze(-1)
            x = F.normalize((hid * mask).sum(1) / mask.sum(1), dim=1)
            assert torch.isfinite(x).all()
            self.cache.update(zip(batch, x.numpy()))
        return np.stack([self.cache[s] for s in texts])


def groups(t, brain, emb):
    parent = list(range(len(t)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    def norm(w):
        return " ".join(re.findall(r"[a-z0-9]+", w.lower()))

    ca = read(BASE / "task25_knowledge/inputs/concepts.json")
    aliases = {}
    for c in ca:
        aliases.setdefault(norm(c["name"]), set()).update(
            norm(s) for s in re.split("[,;|]", c.get("alias") or "") if s.strip()
        )
    seen = {}
    for i, r in t.iterrows():
        keys = [
            ("name", n)
            for n in {norm(r["query"]), norm(r.title)}
            | aliases.get(norm(r.title), set())
        ]
        keys.extend([("feature", r.model_feature), ("definition", norm(r.definition))])
        if np.ptp(brain[i]):
            keys.append(("map", hashlib.sha256(brain[i].tobytes()).hexdigest()))
        for k in keys:
            if k in seen:
                join(i, seen[k])
            seen[k] = i
    lookup = dict(zip(t["query"], t.index))
    # Common synonyms differing in orthography, abbreviation, or noun/verb form.
    for words in [
        ("short term memory", "short-term memory"),
        ("audition", "auditory perception"),
        ("vision", "visual perception"),
        ("olfaction", "olfactory perception"),
        ("selective attention", "attentional selection"),
        ("response inhibition", "inhibitory control"),
        ("motor imagery", "motor imagination"),
        ("explicit memory", "declarative memory"),
        ("implicit memory", "nondeclarative memory"),
    ]:
        keep = [lookup[w] for w in words if w in lookup]
        for j in keep[1:]:
            join(keep[0], j)
    i, j = np.where(np.triu(emb @ emb.T >= 0.92, 1))
    for a, b in zip(i, j):
        join(a, b)
    group = np.array([find(i) for i in range(len(t))])
    rng = np.random.default_rng(SEED)
    ordered = list(rng.permutation(np.unique(group)))
    ordered.sort(key=lambda g: -(group == g).sum())
    counts = np.zeros(5, int)
    fold = np.empty(len(t), int)
    for g in ordered:
        j = counts.argmin()
        fold[group == g] = j
        counts[j] += (group == g).sum()
    assert len(set(np.unique(fold))) == 5
    return group, fold


def head(dim):
    return nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 64))


class Paired(nn.Module):
    def __init__(self, T, B):
        super().__init__()
        self.text = head(T)
        self.brain = head(B)

    def encode(self, x, side):
        return F.normalize(getattr(self, side)(x), dim=-1)


def fit(X, Y, ids, g, epochs=50):
    torch.manual_seed(SEED)
    m = Paired(X.shape[1], Y.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    mean = Y[ids].mean(0)
    std = Y[ids].std(0).clamp_min(0.01)
    for ep in range(epochs):
        for ix in torch.randperm(len(ids)).split(64):
            sel = ids[ix.numpy()]
            a = m.encode(X[sel], "text")
            b = m.encode((Y[sel] - mean) / std, "brain")
            score = a @ b.T / 0.07
            # Treat exact pair as positive; near-synonym group members are not negatives.
            same = torch.as_tensor(g[sel, None] == g[sel][None, :])
            same.fill_diagonal_(False)
            score = score.masked_fill(same, -1e4)
            y = torch.arange(len(sel))
            loss = (F.cross_entropy(score, y) + F.cross_entropy(score.T, y)) / 2
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval(), mean, std


def ranking(scores, target):
    v = scores[target]
    before = int((scores > v).sum())
    n = int((scores == v).sum())
    return dict(
        rank=before + (n + 1) / 2,
        top1=max(0, min(n, 1 - before)) / n,
        top5=max(0, min(n, 5 - before)) / n,
    )


# Explicit CA targets chosen by meaning, without consulting learned rankings. Broad proxies reported separately.
GOLD = {
    "motor": ("response execution", "proxy"),
    "semantic": ("semantic processing", "near"),
    "auditory": ("audition", "near"),
    "visual": ("visual perception", "near"),
    "motor imagery": ("imagination", "proxy"),
    "action observation": ("action perception", "proxy"),
    "speech": ("speech processing", "proxy"),
    "episodic memory": ("explicit memory", "near"),
}


def sleuth(t, snapshot=None):
    import nibabel as nib

    ds = pd.read_csv(snapshot if snapshot is not None else PR / "domain_snapshot.tsv", sep="\t", keep_default_na=False)
    ds = ds.loc[ds.status.isin(["已有正式结果", "新增已计算"])].copy()
    with np.load(BASE / "data/multiscale_20261117/geometry.npz") as z:
        r = z["row_A01_379"]
        ok = r > 0
        r = r[ok]
        pts = z["xyz_mni_mm"][ok]
        w = z["support_measure"][ok]
    den = np.bincount(r, weights=w, minlength=380)[1:]
    out = []
    for _, d in ds.iterrows():
        legacy = d.legacy_key != "NA"
        folder = (
            BASE
            / ("task35_sleuth" if legacy else "task35_wv1")
            / "private"
            / (d.legacy_key if legacy else d.domain.replace("/", "_"))
        )
        img = nib.load(folder / "ALE_stat.nii.gz")
        v = map_coordinates(
            img.get_fdata(),
            nib.affines.apply_affine(np.linalg.inv(img.affine), pts).T,
            order=1,
        )
        raw = np.bincount(r, weights=w * v, minlength=380)[1:] / den
        assert len(raw) == 379 and np.isfinite(raw).all()
        name, kind = GOLD.get(d["query"], (d["query"], "exact"))
        gold = t.index[(t["query"] == name) & (t.node_type == "concept")].tolist()
        out.append((d, name, kind, gold[0] if gold else None, raw))
    return out


def main(smoke=False):
    t = vocab()
    torch.set_num_threads(1)
    frozen = Frozen()
    with np.load(K / read(K / "index.json")["HCP-YA/Glasser379"]["file"]) as z:
        raw = z["raw"][t.term_id]

    def enc(col, values):
        path = PR / (col + ".npy")
        if not path.exists():
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, frozen.encode(list(values)))
            tmp.replace(path)
        return np.load(path)

    T = enc("described", t.title + ". " + t.definition)
    N = enc("names", t.title)
    D = enc("definitions", t.definition)
    gr, fold = groups(t, raw, T)
    usable = np.ptp(raw, axis=1) > 0
    Y = torch.tensor(unit(raw - raw.mean(1, keepdims=True)), dtype=torch.float32)
    X = torch.tensor(T, dtype=torch.float32)
    t["group_id"] = gr
    t["fold"] = fold
    t["usable_brain"] = usable
    table(
        t[
            [
                "term_id",
                "title",
                "node_type",
                "model_feature",
                "group_id",
                "fold",
                "usable_brain",
            ]
        ],
        "concept_folds",
    )
    rx = []
    external = []
    cross = sleuth(t)
    allc = np.flatnonzero(t.node_type == "concept")
    for k in range(5):
        train = np.flatnonzero((fold != k) & usable)
        te = np.flatnonzero((fold == k) & usable)
        assert not set(gr[train]) & set(gr[te])
        cp = PR / f"alignment_fold_{k}.pt"
        if cp.exists() and not smoke:
            z = torch.load(cp, map_location="cpu", weights_only=True)
            m = Paired(X.shape[1], Y.shape[1]).eval()
            assert z["train"] == train.tolist()
            m.load_state_dict(z["model"])
            mu, sd = z["mu"], z["sd"]
        else:
            m, mu, sd = fit(X, Y, train, gr, epochs=1 if smoke else 50)
            if not smoke:
                tmp = cp.with_suffix(".tmp")
                torch.save(
                    dict(train=train.tolist(), model=m.state_dict(), mu=mu, sd=sd), tmp
                )
                tmp.replace(cp)
        if not smoke:
            dump(ROOT / "a_status.json", dict(phase="retrieval", fold=k + 1, total=5))
        with torch.inference_mode():
            for typ in ["concept", "disease"]:
                idx = te[t.node_type.to_numpy()[te] == typ]
                if not len(idx):
                    continue
                a = m.encode(X[idx], "text")
                b = m.encode((Y[idx] - mu) / sd, "brain")
                for meth, S in [
                    ("InfoNCE", (b @ a.T).numpy()),
                    ("text_only_name_vs_definition", N[idx] @ D[idx].T),
                ]:
                    for direction, M in [("brain_to_text", S), ("text_to_brain", S.T)]:
                        for j, i in enumerate(idx):
                            rx.append(
                                dict(
                                    fold=k,
                                    type=typ,
                                    direction=direction,
                                    method=meth,
                                    term_id=t.term_id[i],
                                    n=len(idx),
                                    **ranking(M[j], j),
                                )
                            )
                for direction in ["brain_to_text", "text_to_brain"]:
                    for i in idx:
                        rx.append(
                            dict(
                                fold=k,
                                type=typ,
                                direction=direction,
                                method="random_expected",
                                term_id=t.term_id[i],
                                n=len(idx),
                                rank=(len(idx) + 1) / 2,
                                top1=1 / len(idx),
                                top5=min(5, len(idx)) / len(idx),
                            )
                        )
            gallery = m.encode(X[allc], "text")
            for d, name, kind, j, vec in cross:
                if j is None:
                    if k == 0:
                        external.append(
                            dict(
                                domain=d.domain,
                                target=name,
                                mapping="no_gallery_target",
                                n=len(allc),
                            )
                        )
                    continue
                if fold[j] != k:
                    continue
                v = torch.tensor(unit((vec - vec.mean())[None, :]), dtype=torch.float32)
                scores = (
                    (m.encode((v - mu) / sd, "brain") @ gallery.T).flatten().numpy()
                )
                external.append(
                    dict(
                        domain=d.domain,
                        target=name,
                        mapping=kind,
                        n=len(allc),
                        fold=k,
                        **ranking(scores, int(np.where(allc == j)[0][0])),
                    )
                )
    if smoke:
        return
    assert len(external) == len(cross)
    table(rx, "retrieval_by_concept")
    df = pd.DataFrame(rx)
    table(
        df.groupby(["type", "direction", "method"])[["top1", "top5", "rank"]]
        .mean()
        .reset_index(),
        "retrieval",
    )
    table(external, "cross_source")
    m, mu, sd = fit(X, Y, np.flatnonzero(usable), gr)
    torch.save(m.text.state_dict(), PR / "text_head.pt")
    dump(
        ROOT / "a_done.json",
        dict(
            eligible=int(usable.sum()),
            gallery=len(allc),
            cross_domains=len(external),
            folds=5,
            constant_concepts=int(((~usable) & (t.node_type == "concept")).sum()),
        ),
    )


if __name__ == "__main__":
    import sys

    main("--smoke" in sys.argv)
