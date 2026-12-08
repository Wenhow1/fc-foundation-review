"""Read the audited FCs once and verify them against the frozen partition."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from cache_stage3 import audited_views
from fcfoundation.data import FCSubjectDataset, validate_fc
from fcfoundation.training import atomic_checkpoint, data_digest, digest


def main():
    p = argparse.ArgumentParser()
    for key in ("qc","metadata","stage1","output"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    protocol = json.loads((a.stage1/"protocol.json").read_text())
    split = json.loads((a.stage1/"split.private.json").read_text())
    context = json.loads((a.stage1/"context.json").read_text())
    assert digest(split) == protocol["provenance"]["split_sha256"]
    manifest = a.qc/"eligible_subject_manifest.tsv"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == protocol["provenance"]["manifest_sha256"]
    data = {"split_sha256": digest(split)}
    for part in ("train","validation"):
        keys = set(map(tuple,split[part]))
        ds = FCSubjectDataset(manifest,a.qc/"matrix_checks.jsonl",a.metadata,keys)
        rows = []
        for i in range(len(ds)):
            s = ds[i]
            rows.append({"subject_key":s["subject_key"], "scan_directory":s["scan_directory"],
                         "views":[{"atlas_id":v["atlas_id"],"fc":v["fc"]} for v in s["views"]]})
            if (i+1)%250 == 0: print(part,i+1,flush=True)
        assert data_digest(rows) == context[part+"_data_sha256"]
        data[part] = rows
    val = data["validation"]
    scans = audited_views(a.qc/"matrix_checks.jsonl", {s["subject_key"] for s in val})
    second = []
    for s in val:
        candidates = dict(scans[s["subject_key"]])
        del candidates[s["scan_directory"]]
        assert len(candidates)==1
        directory, records = next(iter(candidates.items()))
        assert Path(directory).name=="rfMRI_REST2"
        views = []
        for v in s["views"]:
            n=len(v["fc"]);r=records[n]
            assert r["atlas"]==v["atlas_id"]
            fc=np.loadtxt(r["txt_path"],dtype=np.float32)
            validate_fc(fc,n)
            views.append({"atlas_id":v["atlas_id"],"fc":torch.from_numpy(fc)})
        second.append({"subject_key":s["subject_key"],"views":views})
    data["second"] = second
    atomic_checkpoint(a.output,data)


if __name__ == "__main__":
    main()
