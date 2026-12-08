"""Assemble a versioned ROI knowledge bank from published W; run on school CPU."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_index(folder):
    return json.loads((folder / "index.json").read_text())


def checked(folder, entry):
    path = folder / entry["file"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Changed matrix: {path}")
    return np.load(path, allow_pickle=False)


def prepare(base, snapshot, out):
    k25 = base / "task25_knowledge"
    os.chdir(k25 / "repo")
    sys.path.insert(0, str(k25 / "repo/scripts/knowledge25"))
    from neuroquery import NeuroQueryModel
    from project import Sampler, get_ledgers, l1, support
    from scipy import sparse

    v0 = k25 / "repo/reports/knowledge_w_v0"
    v1 = snapshot / "W_full"
    idx0, idx1 = read_index(v0), read_index(v1)
    registry = pd.read_csv(snapshot / "domain_agreement.tsv", sep="\t").sort_values("domain")
    terms = pd.read_csv(v0 / "terms.tsv", sep="\t").set_index("query")
    assert len(idx1) == 26 and len(registry) == registry.domain.nunique() == 59
    with checked(v1, next(iter(idx1.values()))) as first:
        known = set(first["domains"])
    assert len(known)==59
    assert registry["use_weight_by_default"].dtype == bool and registry["use_weight_by_default"].sum()==45
    assert registry.loc[~registry.use_weight_by_default,"low_sample"].sum()==12
    model = NeuroQueryModel.from_data_dir(k25 / "inputs/neuroquery_model")
    vocab = list(model.full_vocabulary())
    corpus = model.corpus_info["tfidf"].tocsc()
    registry = registry.reset_index(drop=True)
    extra_vectors = []
    metadata = []
    mask = np.asarray(model.mask_img.dataobj).astype(bool)
    for row in registry.itertuples():
        key = row.domain if row.domain in known else row.legacy_key
        result = model.transform([row.query])
        used = result["raw_tfidf"][0].nonzero()[1]
        assert set(row.model_features.split(" | ")) == {vocab[i] for i in used}
        count = int(corpus[:, used].getnnz(axis=1).astype(bool).sum())
        assert key in known
        if row.use_weight_by_default:
            source, index = "Sleuth_v1", key
        elif row.query in terms.index:
            source, index = "NeuroQuery_v0", int(terms.loc[row.query, "term_id"])
        else:
            source, index = "NeuroQuery_v0_exact_query_extension", len(extra_vectors)
            extra_vectors.append(np.asarray(result["brain_map"][0].dataobj)[mask])
        measured = bool(row.use_weight_by_default)
        if measured:
            assert np.isfinite(row.voxel_pearson)
        r = max(0., float(row.voxel_pearson)) if measured else min(.5, .5*np.log1p(count)/np.log1p(1000))
        metadata.append(dict(domain=row.domain, query=row.query, source=source, index=index,
                             use_weight_by_default=measured, low_sample=bool(row.low_sample),
                             voxel_pearson=row.voxel_pearson, document_count=count, r=float(r), reliability="voxel_pearson" if measured else "literature_default"))
    assert sum(x["source"] == "Sleuth_v1" for x in metadata) == 45
    ref = base / "data/multiscale_20261117"
    geom_file = ref / "geometry.npz"
    with np.load(geom_file) as z:
        geom = {k:z[k] for k in z.files if k in ("support_measure","xyz_mni_mm") or k.startswith("row_")}
    ledgers = get_ledgers(geom)
    own, = (base / "intake_20261110/extracted/A24").glob("FC_Parameter*/FC_Parameter_Extraction/FC_parameter_extraction/Reslice_detached_AAL")
    # Carry a published working-memory row through every additional projection.
    wm = terms.loc["working memory"]
    vectors = np.load(k25 / "maps/vectors.npy", mmap_mode="r")
    vector = vectors[int(wm.term_id)]
    sampler = Sampler(model.mask_img, vector)
    all_vectors = np.asarray([vector, *extra_vectors]).T
    out.mkdir(exist_ok=True, parents=True)
    cells = {}
    for cell, entry in idx1.items():
        old = idx0[cell]
        target = out / (old["support"] + ".npz")
        with checked(v1, entry) as a, checked(v0, old) as b:
            domain_ids = a["domains"].tolist()
            assert set(domain_ids) == known
            np.testing.assert_array_equal(a["labels"], b["labels"])
            if target.name not in [v["file"] for v in cells.values()]:
                frame = pd.read_csv(old["ledger"], sep="\t")
                assert digest(Path(old["ledger"])) == old["ledger_sha256"]
                rows = [sampler.row(p, w)[0] for p,w in support(cell,frame,ref,geom,ledgers,own,{})]
                projected = (sparse.vstack(rows) @ all_vectors).T
                np.testing.assert_allclose(projected[0], b["raw"][int(wm.term_id)], atol=2e-6)
                raw = []
                for item in metadata:
                    key = item["index"]
                    if item["source"] == "Sleuth_v1":
                        raw.append(a["raw"][domain_ids.index(key)])
                    elif item["source"] == "NeuroQuery_v0":
                        j, = np.flatnonzero(b["term_id"] == key)
                        raw.append(b["raw"][j])
                    else:
                        raw.append(projected[1+key])
                raw = np.array(raw, dtype="f4")
                assert np.isfinite(raw).all()
                W = l1(raw).T.copy()
                for j,item in enumerate(metadata):
                    if item["source"]=="Sleuth_v1":
                        np.testing.assert_allclose(W[:,j],a["positive_l1"][domain_ids.index(item["index"])],atol=1e-7)
                assert (W.sum(0)>0).all()
                np.savez_compressed(target, W=W, raw=raw, labels=a["labels"], domains=registry.domain.to_numpy(dtype=str))
        cells[cell] = dict(file=target.name, sha256=digest(target), v0=old["sha256"], v1=entry["sha256"])
    pd.DataFrame(metadata).to_csv(out / "domains.tsv",sep="\t",index=False)
    (out / "index.json").write_text(json.dumps(cells, indent=2))
    from materials import seal
    seal(snapshot,out)
    print("Built", len(cells), "cells and", len(metadata), "domains", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base","snapshot","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    prepare(args.base.resolve(),args.snapshot.resolve(),args.out.resolve())
