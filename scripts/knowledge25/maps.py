"""Create public MNI maps and record the exact vocabulary, documents and definitions."""

import argparse
import hashlib
import html
import json
import re
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from neuroquery import NeuroQueryModel
from public_inputs import MODEL, norm
from scipy import sparse

OUT = Path("reports/knowledge_w_v0")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(rows, path):
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False, lineterminator="\n")


def save_json(obj, path):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def main(inputs, cache):
    cache.mkdir(parents=True, exist_ok=True)
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    model_dir = inputs / "neuroquery_model"
    assert (
        digest(inputs / "model.zip")
        == "74c9963496ce56302e7385f4573df3ead6a5721dd3043888e0532639738b3f6f"
    )
    model = NeuroQueryModel.from_data_dir(model_dir)
    voc = list(model.full_vocabulary())
    freq = model.document_frequencies()
    alias = json.loads(
        (model_dir / "vocabulary.csv_voc_mapping_identity.json").read_text()
    )
    prefix = "data-neuroquery_version-1_vocab-neuroquery7547_"
    vocab_file = inputs / (prefix + "vocabulary.txt")
    surface = vocab_file.read_text().splitlines()
    count_files = [
        inputs / (prefix + "source-" + field + "_type-count_features.npz")
        for field in ["title", "abstract", "keywords", "body"]
    ]
    counts = sparse.load_npz(count_files[0]).astype(bool)
    for f in count_files[1:]:
        counts = counts.maximum(sparse.load_npz(f).astype(bool))
    assert counts.shape == (model.corpus_info["tfidf"].shape[0], len(surface))
    exact = dict(zip(surface, np.asarray(counts.sum(axis=0)).ravel().tolist()))
    assert set(surface) == set(voc) | set(alias)
    ca = defaultdict(list)
    definitions = []
    for c in sorted(
        json.loads((inputs / "concepts.json").read_text()), key=lambda x: x["id"]
    ):
        term = norm(c["name"])
        if term in exact:
            ca[term].append(c)
    disease = json.loads((inputs / "diseases.json").read_text())
    records = []
    for kind, terms in [
        ("concept", sorted(ca)),
        ("disease", sorted(disease)),
        ("qc_query", ["self referential"]),
    ]:
        for term in terms:
            term_id = len(records)
            if kind == "concept":
                entries = ca[term]
                title = entries[0]["name"]
                for c in entries:
                    definition = html.unescape(
                        re.sub(r"<[^>]+>", "", c.get("definition_text") or "")
                    )
                    if definition.strip().lower() in {"none", "n/a", "null"}:
                        definition = ""
                    definitions.append(
                        (
                            term_id,
                            c["name"],
                            c["id"],
                            " ".join(definition.split()),
                            "https://www.cognitiveatlas.org/concept/id/"
                            + c["id"]
                            + "/",
                        )
                    )
            elif kind == "disease":
                d = disease[term]
                title = d["title"]
                definitions.append(
                    (
                        term_id,
                        d["descriptor"],
                        d["descriptor_url"].split("/")[-1][:-5],
                        d["definition"],
                        d["definition_url"],
                    )
                )
            else:
                title = "self-referential processing"
            feature = alias.get(term, term)
            records.append(
                {
                    "term_id": term_id,
                    "node_type": kind,
                    "title": title,
                    "query": term,
                    "model_feature": feature,
                    "model_column": voc.index(feature),
                    "document_count": exact[term],
                    "model_feature_document_count": int(freq[feature]),
                    "low_frequency": bool(exact[term] < 50),
                }
            )
    df = pd.DataFrame(
        definitions,
        columns=["term_id", "source_label", "source_id", "definition", "url"],
    )
    table(df, out / "definitions.tsv")
    corpus_size = model.corpus_info["tfidf"].shape[0]
    mask = np.asarray(model.mask_img.dataobj).astype(bool)
    vectors = np.zeros((len(records), mask.sum()), dtype=np.float32)
    for start in range(0, len(records), 12):
        batch = records[start : start + 12]
        result = model.transform([r["query"] for r in batch])
        for k, (rec, img) in enumerate(zip(batch, result["brain_map"])):
            f = cache / f"term_{rec['term_id']:04}.nii.gz"
            nib.save(img, f)
            vals = np.asarray(img.dataobj)[mask]
            assert np.isfinite(vals).all()
            rec["constant_map"] = bool(np.ptp(vals) == 0)
            vectors[rec["term_id"]] = vals
            used = result["raw_tfidf"][k].nonzero()[1]
            rec.update(
                map_file=f.name,
                map_sha256=digest(f),
                input_features="|".join(voc[j] for j in sorted(used)),
            )
        print("maps", start + len(batch), flush=True)
    np.save(cache / "vectors.npy", vectors)
    table(records, out / "terms.tsv")
    files = {
        str(p.relative_to(model_dir)): digest(p)
        for p in sorted(model_dir.rglob("*"))
        if p.is_file()
    }
    sources = {
        "model_url": MODEL,
        "archive_sha256": digest(inputs / "model.zip"),
        "model_files": files,
        "packages": {
            k: version(k)
            for k in [
                "neuroquery",
                "numpy",
                "scipy",
                "nibabel",
                "nilearn",
                "scikit-learn",
                "pandas",
            ]
        },
        "corpus_documents": corpus_size,
        "model_features": len(voc),
        "brain_voxels": int(mask.sum()),
        "affine": model.mask_img.affine.tolist(),
        "shape": list(mask.shape),
        "count_sources": [
            {"url": MODEL.rsplit("/", 1)[0] + "/data/" + p.name, "sha256": digest(p)}
            for p in [vocab_file, *count_files]
        ],
        "other_sources": json.loads((inputs / "refs.json").read_text()),
    }
    save_json(sources, out / "sources.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    main(args.inputs, args.cache)
