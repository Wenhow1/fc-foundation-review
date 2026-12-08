"""Verify published row order, normalization, map and matrix hashes, and PyG readback."""

import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch_geometric
from load_graph import load_graph
from neuroquery import NeuroQueryModel
from public_inputs import REP


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(out, cache, inputs):
    terms = pd.read_csv(out / "terms.tsv", sep="\t")
    idx = json.loads((out / "index.json").read_text())
    cells = [k for k in idx if "/" in k]
    assert len(cells) == 26 and len(idx) == 30
    for term in terms.itertuples():
        assert sha(cache / term.map_file) == term.map_sha256
    model = NeuroQueryModel.from_data_dir(inputs / "neuroquery_model")
    single_errors = {}
    for query in REP:
        term = terms.loc[terms["query"] == query].iloc[0]
        single = model(query)["brain_map"].get_fdata()
        saved = nib.load(cache / term.map_file).get_fdata()
        single_errors[query] = float(np.max(np.abs(single - saved)))
        np.testing.assert_allclose(single, saved, atol=2e-6)
    nodes = pd.read_csv(out / "nodes.tsv", sep="\t")
    edges = pd.read_csv(out / "edges.tsv.gz", sep="\t")
    errors = []
    total_columns = 0
    empty_rows = 0
    zeros = 0
    for key, rec in idx.items():
        p = out / rec["file"]
        assert sha(p) == rec["sha256"]
        if "/" in key:
            total_columns += rec["columns"]
        with np.load(p) as z:
            np.testing.assert_array_equal(z["term_id"], terms.term_id)
            assert z["raw"].shape == (len(terms), rec["columns"])
            for prefix in ("", "control_"):
                raw = z[prefix + "raw"].astype(float)
                actual = z[prefix + "positive_l1"]
                pos = np.maximum(raw, 0)
                den = np.nansum(pos, axis=1, keepdims=True)
                expect = np.divide(
                    pos, den, out=np.where(np.isnan(raw), np.nan, 0.0), where=den > 0
                )
                np.testing.assert_allclose(
                    expect, actual, atol=2e-7, rtol=1e-6, equal_nan=True
                )
                errors.append(float(np.nanmax(abs(expect - actual))))
            if rec["family"] == "network":
                n = nodes.loc[nodes.scale == key].sort_values("scale_id")
                term_nodes = nodes.loc[nodes.node_type != "network"].node_id.to_numpy()
                for rel, field in [(0, "raw"), (1, "positive_l1")]:
                    e = edges.loc[
                        (edges.relation_id == rel) & edges.dst.isin(n.node_id)
                    ].sort_values(["src", "dst"])
                    np.testing.assert_allclose(
                        e.weight.to_numpy(), z[field][term_nodes].ravel(), atol=1e-7
                    )
            if "/" in key:
                zeros += int((np.nansum(z["positive_l1"], axis=1) == 0).sum())
                empty_rows += int(np.isnan(z["raw"]).all(axis=0).sum())
    data = load_graph(out)
    both = load_graph(out, bidirectional=True)
    assert data.edge_index.device.type == "cpu" and data.num_edges * 2 == both.num_edges
    assert data.num_edges == len(edges) and data.num_nodes == len(nodes)
    manifest = {
        str(p.relative_to(out)): sha(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "verification.json"
    }
    receipt = {
        "cells": len(cells),
        "roi_columns_including_shared": total_columns,
        "unique_roi_supports": len({idx[k]["file"] for k in cells}),
        "maps_verified": len(terms),
        "official_single_query_max_abs_errors": single_errors,
        "largest_absolute_normalization_error": max(errors),
        "missing_roi_columns": empty_rows,
        "zero_positive_mass_term_cell_rows": zeros,
        "pyg_version": torch_geometric.__version__,
        "pyg_nodes": data.num_nodes,
        "pyg_edges": data.num_edges,
        "bidirectional_edges": both.num_edges,
        "sha256": manifest,
    }
    (out / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
