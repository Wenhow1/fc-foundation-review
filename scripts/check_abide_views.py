"""Aggregate audit of ABIDE candidate views before a frozen downstream probe."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from fcfoundation.data import validate_fc
from fcfoundation.training import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = args.root/"meta"/"Phenotypic_V1_0b_preprocessed1.csv"
    with table.open(encoding="utf-8-sig") as handle:
        phenotype = defaultdict(list)
        for row in csv.DictReader(handle):
            phenotype[row["FILE_ID"]].append(row)
    eligible = defaultdict(list)
    inventories = []
    view_checks = {}
    for subdir, suffix, nodes in [
        ("processed_aal116","_aal116.npy",116),
        ("processed_corr_mat_combined","_power.npy",264),
        ("processed_corr_mat_combined_glasser","_glasser.npy",360),
    ]:
        files = sorted((args.root/"fmri"/subdir).glob("*"+suffix))
        keys = {f.name[:-len(suffix)] for f in files}
        assert files and len(keys)==len(files)
        inventories.append(keys)
        issues = Counter()
        for path in files:
            try:
                fc = np.load(path, allow_pickle=False)
                validate_fc(fc,nodes)
            except (ValueError,OSError) as exc:
                issues[str(exc)] += 1
            else:
                eligible[path.name[:-len(suffix)]].append(nodes)
        view_checks[nodes] = {"files":len(files),"accepted":len(files)-sum(issues.values()),"issues":dict(issues)}
    common = set.intersection(*inventories)
    assert len(common) == 823 and all(len(s)==len(common) for s in inventories)
    assert all(len(phenotype[key]) == 1 for key in common)
    assert len({phenotype[k][0]["SUB_ID"] for k in common}) == len(common)
    strata = {}
    for count in range(4):
        keys = [k for k in common if len(eligible[k])==count]
        rows = [phenotype[k][0] for k in keys]
        strata[str(count)] = {"people":len(keys),"site_codes":len({r["SITE_ID"] for r in rows}),
                              "diagnosis_codes":dict(Counter(r["DX_GROUP"] for r in rows))}
    atomic_json(args.output,{
        "source_table":table.name,"table_sha256":hashlib.sha256(table.read_bytes()).hexdigest(),
        "unique_people_with_three_files_and_phenotype":len(common),
        "all_site_codes":len({phenotype[k][0]["SITE_ID"] for k in common}),
        "all_diagnosis_codes":dict(Counter(phenotype[k][0]["DX_GROUP"] for k in common)),
        "views":view_checks,"strata_by_number_of_accepted_views":strata,
        "at_least_one_view":len(common)-strata["0"]["people"],
        "scope":"Current FC adapter input checks and join only. ROI ordering, site harmonization and downstream model evaluation remain to be assessed."
    })


if __name__ == "__main__":
    main()
