"""Identity of the preregistered 45-Sleuth / 14-NeuroQuery material release."""
import csv
import hashlib
import json
import math
from pathlib import Path

AGREEMENT = "a312568394ff5b1266f7c7a590819ae57b1a19f5b39a65418500ac4effb7f930"
W_FULL = "94cbf461e651aef7b0178fc12af258bfc3ce01cd764c75b529ee38689be2da13"
RELEASE = "sleuth45-nq14-88b2fcd"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bank(folder):
    receipt=json.loads((folder/"material.json").read_text())
    assert receipt["release"]==RELEASE and receipt["agreement_sha256"]==AGREEMENT
    assert receipt["W_full_index_sha256"]==W_FULL
    for name in ("domains.tsv","index.json","text.npz"):
        assert receipt["files"][name]==sha(folder/name)
    with (folder/"domains.tsv").open() as file:
        rows=list(csv.DictReader(file,delimiter="\t"))
    assert len({r["domain"] for r in rows})==len(rows)==59
    assert sum(r["source"]=="Sleuth_v1" for r in rows)==45
    assert sum(r["low_sample"]=="True" for r in rows if r["use_weight_by_default"]=="False")==12
    for r in rows:
        sleuth=r["use_weight_by_default"]=="True"
        assert sleuth==(r["source"]=="Sleuth_v1") and sleuth==(r["reliability"]=="voxel_pearson")
        if sleuth:
            expected=max(0.,float(r["voxel_pearson"]))
        else:
            assert r["source"] in ("NeuroQuery_v0","NeuroQuery_v0_exact_query_extension")
            expected=.5*min(1.,math.log1p(int(r["document_count"]))/math.log1p(1000))
        assert math.isclose(float(r["r"]),expected,abs_tol=1e-12)
    return receipt


def seal(snapshot,folder):
    assert sha(snapshot/"domain_agreement.tsv")==AGREEMENT and sha(snapshot/"W_full/index.json")==W_FULL
    with (snapshot/"domain_agreement.tsv").open() as stream:
        official={r["domain"]:r for r in csv.DictReader(stream,delimiter="\t")}
    with (folder/"domains.tsv").open() as stream:
        for row in csv.DictReader(stream,delimiter="\t"):
            ref=official[row["domain"]]
            for key in ("query","use_weight_by_default","low_sample"):
                assert row[key]==ref[key]
            assert math.isclose(float(row["voxel_pearson"]),float(ref["voxel_pearson"]),abs_tol=1e-12)
    idx=json.loads((folder/"index.json").read_text())
    published=json.loads((snapshot/"W_full/index.json").read_text())
    assert set(idx)==set(published) and len(idx)==26
    for cell,meta in idx.items():
        assert meta["v1"]==published[cell]["sha256"] and meta["sha256"]==sha(folder/meta["file"])
    receipt=dict(release=RELEASE,agreement_sha256=AGREEMENT,W_full_index_sha256=W_FULL,
                 files={name:sha(folder/name) for name in ("domains.tsv","index.json","text.npz")})
    (folder/"material.json").write_text(json.dumps(receipt,indent=2))
    return verify_bank(folder)


if __name__=="__main__":
    import sys
    seal(*map(Path,sys.argv[1:]))
