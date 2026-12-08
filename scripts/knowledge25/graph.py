"""Export typed, atlas-independent nodes and weighted edges with contiguous int IDs."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from maps import OUT, save_json, table
from project import SCALES

RELATIONS = [
    (
        "network_raw",
        "model_map+network_support",
        "Signed mean of NeuroQuery brain_map over the named network",
    ),
    (
        "network_positive_l1",
        "model_map+network_support",
        "Positive part of the network mean divided by the term's positive sum within the scale",
    ),
    (
        "semantic_cosine",
        "neuroquery_model/smoothing/V.npy",
        "Cosine of the two matching vocabulary rows in the released semantic embedding",
    ),
    (
        "spatial_pearson",
        "model_map+neuroquery_mask",
        "Pearson correlation of the signed maps across all model mask voxels",
    ),
]


def build(inputs, cache):
    terms = pd.read_csv(OUT / "terms.tsv", sep="\t")
    terms = terms.loc[terms.node_type != "qc_query"].copy()
    np.testing.assert_array_equal(terms.term_id, np.arange(len(terms)))
    desc = pd.read_csv(OUT / "definitions.tsv", sep="\t").fillna("")
    nodes = [
        {
            "node_id": r.term_id,
            "node_type": r.node_type,
            "label": r.title,
            "term_id": r.term_id,
            "document_count": r.document_count,
            "low_frequency": r.low_frequency,
            "constant_map": r.constant_map,
            "scale": "",
            "scale_id": "",
            "description": " | ".join(
                x for x in desc.loc[desc.term_id == r.term_id, "definition"] if x
            ),
        }
        for r in terms.itertuples()
    ]
    edges = []
    index = json.loads((OUT / "index.json").read_text())

    def append(src, dst, weight, rel):
        assert np.isfinite(weight).all()
        edges.append(
            pd.DataFrame(
                {
                    "src": src,
                    "dst": dst,
                    "weight": weight,
                    "relation_id": rel,
                    "source": RELATIONS[rel][1],
                    "weight_definition": RELATIONS[rel][0],
                }
            )
        )

    for scale in SCALES:
        with np.load(OUT / index[scale]["file"]) as z:
            start = len(nodes)
            for i, label in enumerate(z["labels"]):
                nodes.append(
                    {
                        "node_id": start + i,
                        "node_type": "network",
                        "label": label,
                        "term_id": "",
                        "scale": scale,
                        "scale_id": i + 1,
                        "description": "",
                    }
                )
            for rel, field in enumerate(("raw", "positive_l1")):
                mat = z[field][terms.term_id]
                row, col = np.where(np.isfinite(mat))
                append(row, col + start, mat[row, col], rel)
    X = np.load(inputs / "neuroquery_model/smoothing/V.npy")[terms.model_column].astype(
        float
    )
    Y = np.asarray(
        np.load(cache / "vectors.npy", mmap_mode="r")[terms.term_id], dtype=float
    )
    Y -= Y.mean(1, keepdims=True)
    s, d = np.triu_indices(len(terms), k=1)
    types = terms.node_type.to_numpy()
    keep = (types[s] == "concept") | (types[d] == "concept")
    s, d = s[keep], d[keep]
    # Store disease-to-concept arcs once and concept pairs in ascending ID order.
    disease = types[d] == "disease"
    src = np.where(disease, d, s)
    dst = np.where(disease, s, d)
    missing = {}
    for rel, arr in [(2, X), (3, Y)]:
        norms = np.linalg.norm(arr, axis=1)
        ok = norms > 0
        arr[ok] /= norms[ok, None]
        sim = np.clip(arr @ arr.T, -1, 1)
        valid = ok[src] & ok[dst]
        missing[RELATIONS[rel][0]] = terms.loc[~ok, "query"].tolist()
        append(src[valid], dst[valid], sim[src[valid], dst[valid]], rel)
    for node in nodes:
        node["description_status"] = (
            "not_applicable"
            if node["node_type"] == "network"
            else "available"
            if node["description"]
            else "source_missing"
        )
    table(nodes, OUT / "nodes.tsv")
    frame = pd.concat(edges, ignore_index=True)
    assert not frame.duplicated(["src", "dst", "relation_id"]).any()
    frame.to_csv(
        OUT / "edges.tsv.gz",
        sep="\t",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0},
    )
    table(
        pd.DataFrame(RELATIONS, columns=["relation", "source", "definition"])
        .rename_axis("relation_id")
        .reset_index(),
        OUT / "relations.tsv",
    )
    save_json(
        {
            "nodes": len(nodes),
            "edges": len(frame),
            "node_types": pd.Series([n["node_type"] for n in nodes])
            .value_counts()
            .to_dict(),
            "relation_counts": frame.groupby("weight_definition").size().to_dict(),
            "undefined": missing,
        },
        OUT / "graph_summary.json",
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
