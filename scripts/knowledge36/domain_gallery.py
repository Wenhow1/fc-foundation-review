"""Re-score a frozen cross-source snapshot; use every domain as a named text candidate."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignment import Frozen, GOLD, Paired, PR, ROOT, ranking, sleuth, unit, vocab

HERE = Path(__file__).resolve().parent


def branch_relation(left, right):
    a, b = left.split("."), right.split(".")
    if a == b:
        return "self"
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    if common == min(len(a), len(b)):
        return "parent_child"
    if common >= 2:
        return "shared_subbranch"
    if common == 1:
        return "top_level_only"
    return "different_top_level"


def save(rows, folder, name):
    table = pd.DataFrame(rows)
    tmp = folder / (name + ".tmp")
    table.to_csv(tmp, sep="\t", index=False, na_rep="NA")
    tmp.replace(folder / (name + ".tsv"))


def test(model_size, verify_only=False):
    torch.set_num_threads(1)
    t = vocab()
    described = np.load(PR / "described.npy")
    folds = pd.read_csv(ROOT / "aggregate/concept_folds.tsv", sep="\t")
    np.testing.assert_array_equal(folds.term_id, t.term_id)
    allc = np.flatnonzero(t.node_type == "concept")
    registry = pd.read_csv(HERE / "domain_texts.tsv", sep="\t", keep_default_na=False)
    assert (
        len(registry) == registry.domain.nunique() == 59
        and registry.target.nunique() == 59
    )
    snapshot = (
        PR / "domain_snapshot.tsv"
        if model_size == 22
        else ROOT.parent / "task35_wv1/aggregate/domain_agreement.tsv"
    )
    old = pd.read_csv(ROOT / "aggregate/cross_source.tsv", sep="\t").set_index("domain")
    available = pd.read_csv(snapshot, sep="\t", keep_default_na=False)
    available = available[available.status.isin(["已有正式结果", "新增已计算"])]
    if not verify_only:
        assert len(available) == model_size and available.domain.nunique() == model_size
    dom = (
        registry.set_index("domain")
        .loc[sorted(old.index) if model_size == 22 else sorted(registry.domain)]
        .reset_index()
    )
    texts = []
    ids = []
    novel = []
    for i, r in dom.iterrows():
        matches = np.flatnonzero((t["query"] == r.target) & (t.node_type == "concept"))
        if len(matches):
            j = int(matches[0])
            texts.append(described[j])
            ids.append(j)
        else:
            assert r.text and r.provenance in ("extended_CA", "domain_description"), (
                r.domain
            )
            texts.append(None)
            ids.append(-1)
            novel.append(i)
    if novel:
        enc = Frozen()
        embeddings = enc.encode(
            [dom.iloc[i].target + ". " + dom.iloc[i].text for i in novel]
        )
        for i, v in zip(novel, embeddings):
            texts[i] = v
    T = np.asarray(texts, dtype=np.float32)
    # Unseen, newly described terms use the held-out fold of the nearest training-vocabulary
    # concept in frozen text space. No ALE features or retrieval scores select this fold.
    anchor = [
        j if j >= 0 else allc[np.argmax(described[allc] @ T[i])]
        for i, j in enumerate(ids)
    ]
    query_folds = folds.fold.to_numpy()[anchor]
    if verify_only:
        assert T.shape == (model_size, 768) and np.isfinite(T).all()
        return
    maps = {entry.domain: v for entry, _, _, _, v in sleuth(t, snapshot)}
    assert set(maps) == set(dom.domain)
    summary = []
    ahead = []
    wide = []
    ties = []
    all_scores = []
    for k in range(5):
        ck = torch.load(
            PR / f"alignment_fold_{k}.pt", map_location="cpu", weights_only=True
        )
        assert (
            ck["train"]
            == np.flatnonzero((folds.fold != k) & folds.usable_brain).tolist()
        )
        m = Paired(768, 379).eval()
        m.load_state_dict(ck["model"])
        with torch.inference_mode():
            gallery = m.encode(torch.tensor(T), "text")
            full = m.encode(torch.tensor(described[allc]), "text")
            for i in np.flatnonzero(query_folds == k):
                r = dom.iloc[i]
                target = r.target
                vec = maps[r.domain]
                u = m.encode(
                    (
                        torch.tensor(
                            unit((vec - vec.mean())[None, :]), dtype=torch.float32
                        )
                        - ck["mu"]
                    )
                    / ck["sd"],
                    "brain",
                )
                sim = (u @ gallery.T).numpy()[0]
                fs = (u @ full.T).numpy()[0]
                assert np.isfinite(sim).all()
                if r.domain in old.index:
                    j = np.flatnonzero(allc == ids[i]).item()
                    assert (
                        target == old.loc[r.domain, "target"]
                        and k == old.loc[r.domain, "fold"]
                    )
                    assert ranking(fs, j)["rank"] == old.loc[r.domain, "rank"]
                if model_size == 22:
                    # Audit: subset the original 574 scores on exactly the original labels.
                    restrict = fs[[np.flatnonzero(allc == j).item() for j in ids]]
                    np.testing.assert_allclose(sim, restrict, atol=1e-6)
                    assert ranking(sim, i) == ranking(restrict, i)
                    j = np.flatnonzero(allc == ids[i]).item()
                    for ix in np.argsort(-fs, kind="stable"):
                        if fs[ix] <= fs[j]:
                            break
                        h = allc[ix]
                        wide.append(
                            dict(
                                domain=r.domain,
                                target=target,
                                ahead=t.iloc[h].title,
                                position=ranking(fs, ix)["rank"],
                                cosine=float(fs[ix]),
                                same_frozen_group=bool(
                                    folds.group_id[h] == folds.group_id[ids[i]]
                                ),
                                frozen_text_cosine=float(described[h] @ T[i]),
                            )
                        )
                detail = []
                for b in np.argsort(-sim, kind="stable"):
                    other = dom.iloc[b]
                    common = (
                        bool(folds.group_id[ids[i]] == folds.group_id[ids[b]])
                        if ids[i] >= 0 and ids[b] >= 0
                        else None
                    )
                    item = dict(
                        domain=r.domain,
                        target=target,
                        candidate_domain=other.domain,
                        candidate=other.target,
                        position=ranking(sim, b)["rank"],
                        taxonomy_relation=branch_relation(r.domain, other.domain),
                        score=float(sim[b]),
                        margin=float(sim[b] - sim[i]),
                        same_frozen_group=common,
                        frozen_text_cosine=float(T[i] @ T[b]),
                    )
                    all_scores.append(item)
                    if sim[b] > sim[i]:
                        ahead.append(item)
                        detail.append(other.target)
                    elif sim[b] == sim[i] and b != i:
                        ties.append(item)
                summary.append(
                    dict(
                        domain=r.domain,
                        target=target,
                        provenance=r.provenance,
                        fold=k,
                        fold_anchor=t.iloc[anchor[i]]["query"],
                        n=len(dom),
                        **ranking(sim, i),
                        higher_count=len(detail),
                        higher_candidates=" | ".join(detail) or "—",
                        tied_other=int((sim == sim[i]).sum() - 1),
                    )
                )
    out = ROOT / "aggregate" / f"domain_gallery_{model_size}"
    out.mkdir(exist_ok=True)
    ranked = pd.DataFrame(summary).sort_values("domain")
    save(ranked, out, "per_domain")
    save(all_scores, out, "all_scores")
    save(ahead, out, "ahead")
    if ties:
        save(ties, out, "tied_other")
    if wide:
        save(wide, out, "ahead_in_original_574")
    base = {"n": model_size, "queries": len(summary)}
    result = [
        dict(
            base, method="InfoNCE", **ranked[["top1", "top5", "rank"]].mean().to_dict()
        ),
        dict(
            base,
            method="random_expected",
            top1=1 / model_size,
            top5=5 / model_size,
            rank=(model_size + 1) / 2,
        ),
    ]
    save(result, out, "summary")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("size", choices=[22, 59], type=int)
    a.add_argument("--verify-texts", action="store_true")
    args = a.parse_args()
    test(args.size, args.verify_texts)
