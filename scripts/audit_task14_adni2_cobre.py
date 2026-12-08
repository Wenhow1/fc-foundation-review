"""Recompute all six task-9 training-candidate FC sets from source ROI time series."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path("/data2/project-user/neurostorm_2d/fc_foundation")
SHARE = Path("/data/data_repo/FC_dataset")
SIZES = {"AAL116": 116, "Power264": 264, "Glasser360": 360}


def signed(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Manifest changed: {path}")
    return data.decode("utf-8-sig")


def write_table(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = signed(PROJECT / "corpus_geometry_audit_20261117/corpus/views.private.tsv",
                      "200d5b87558d637fa7833322c522aedb5cb4a3047fdc52e5d30355b664bb29ed")
    index = json.loads(signed(PROJECT / "corpus_v2_reader_20261117/cache/index.private.json",
                              "e11b5a6e582bd548896ea5a24d94da3eabda4d586625e45d5e298c6bb688082c"))
    allowed = {(p["dataset"], p["id"], a) for p in index if p["dataset"] in ("ADNI2", "COBRE")
               for a in p["atlases"]}
    results, visits = [], {}
    groups = defaultdict(list)
    for row in csv.DictReader(manifest.splitlines(), delimiter="\t"):
        dataset, person, atlas = row["dataset"], row["person_id"], row["atlas"]
        if (dataset, person, atlas) not in allowed:
            continue
        n = SIZES[atlas]
        frames = int(row["frames"])
        assert frames > 8
        fc = Path(row["path"])
        ts = fc.parent.parent / fc.parent.name.replace("processed_corr_mat", "processed_ts") / (fc.stem + "_TS.npy")
        for path in (fc, ts):
            assert path.resolve().is_relative_to(SHARE / dataset) and person in path.name
        x, y = np.load(ts, allow_pickle=False), np.load(fc, allow_pickle=False)
        assert x.shape == (n, frames) and y.shape == (n, n)
        assert np.isfinite(x).all() and np.isfinite(y).all() and np.all(x.std(axis=1) > 0)
        est = np.corrcoef(x)
        ix = np.triu_indices(n, 1)
        r = np.corrcoef(est[ix], y[ix])[0, 1]
        off = ~np.eye(n, dtype=bool)
        error = np.max(np.abs(est[off] - y[off]))
        assert np.isfinite(r)
        record = dict(dataset=dataset, person=person, atlas=atlas, frames=frames, fc=str(fc), ts=str(ts),
                      edge_r=r, max_offdiag_abs_error=error, diagonal_max_abs_error=max(abs(est.diagonal()-y.diagonal())),
                      ts_sha256=hashlib.sha256(ts.read_bytes()).hexdigest(), fc_sha256=hashlib.sha256(fc.read_bytes()).hexdigest())
        results.append(record)
        groups[dataset, atlas].append(record)
        if dataset == "ADNI2" and person not in visits:
            assert re.fullmatch(r"sub-\d{3}S\d{4}", person)
            files = sorted((SHARE / dataset / "raw-bids/ADNI_all" / person).glob("ses-*/func/*_bold.nii*"))
            sessions = sorted({p.parent.parent.name for p in files})
            visits[person] = dict(person=person, fc_stem=fc.stem, sessions_in_ADNI_all="|".join(sessions),
                                  n_sessions=len(sessions), n_runs=len(files))
    assert len(results) == len(allowed) == len({(r["dataset"],r["person"],r["atlas"]) for r in results})
    write_table(out / "pairs.private.tsv", results)
    write_table(out / "visits.private.tsv", list(visits.values()))
    summary = []
    for (dataset, atlas), rows in sorted(groups.items()):
        rs = [r["edge_r"] for r in rows]
        summary.append(dict(dataset=dataset, atlas=atlas, n=len(rs), edges_per_person=SIZES[atlas]*(SIZES[atlas]-1)//2,
                            min_edge_r=min(rs), median_edge_r=np.median(rs), people_ge_099=sum(r>=.99 for r in rs),
                            max_offdiag_abs_error=max(r["max_offdiag_abs_error"] for r in rows),
                            max_diag_abs_error=max(r["diagonal_max_abs_error"] for r in rows)))
    write_table(out / "same_person.tsv", summary)
    print(json.dumps(dict(sessions=Counter(v["n_sessions"] for v in visits.values()),
                          runs=Counter(v["n_runs"] for v in visits.values())),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    audit(parser.parse_args().output)
