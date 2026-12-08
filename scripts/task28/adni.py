"""Cross-check source diagnosis tables against FC visit candidates on school CPU."""
import csv
import json
import hashlib

import numpy as np
import re
import os
from collections import Counter, defaultdict
from pathlib import Path

from prepare import PRIVATE, ROOT, TASK, rows

BASE = TASK.parent / "task14_provenance_20261118/results"


def person_key(value):
    site, rid = re.fullmatch(r"sub-(\d{3})S(\d+)", value.strip()).groups()
    return int(site), int(rid)


def main():
    dates = defaultdict(set)
    names = {}
    for row in rows(BASE / "frame_candidates.private.tsv"):
        key = person_key(row["person"])
        names[key] = row["person"]
        if row["raw_frames"] == row["roi_frames"]:
            dates[key].add(row["session"])
    diagnoses = defaultdict(set)
    source_counts = {}
    for path in sorted((ROOT / "ADNI2/raw-bids/ADNI_otherscan").glob("*/participants*.tsv")):
        records = rows(path)
        source_counts[str(path.relative_to(ROOT / "ADNI2"))] = len(records)
        for row in records:
            diagnoses[person_key(row["participant_id"]), row["session_id"].strip()].add(row["dx"].strip())
    if len(names) != 227:
        raise ValueError("FC candidate count changed")
    labeled = {k for k, date in diagnoses}
    # Historical anonymous X.npy packs contain FCs. An exact FC identity is
    # independently useful even when the clinical visit and label order are absent.
    tri = np.triu_indices(116, 1)
    def signature(a):
        return hashlib.sha256(np.asarray(a[tri], dtype="<f8").tobytes()).digest()
    sizes = ("1.5mm", "2.5mm", "4mm")
    by_size = {size: defaultdict(list) for size in sizes}
    for row in rows(BASE / "pairs.private.tsv"):
        if row["dataset"] != "ADNI2" or row["atlas"] != "AAL116":
            continue
        for size in sizes:
            root = ROOT / "ADNI2/fmri" / ("AAL-" + size) / "processed_corr_mat"
            path = (root / Path(row["fc"]).name).resolve(strict=True)
            assert path.is_relative_to(root)
            by_size[size][signature(np.load(path, allow_pickle=False))].append(person_key(row["person"]))
    assert all(len(b) == 227 and all(len(v) == 1 for v in b.values()) for b in by_size.values())
    packs, member = {}, defaultdict(set)
    for group in ("ADNI", "Control"):
        folder = ROOT / "ADNI2" / group
        y = np.load(folder / "Y.npy", allow_pickle=False)
        counts = {}
        for fname in ("X.npy", "X_1.5mm.npy", "X_2.5mm.npy", "X_4mm.npy"):
            x = np.load(folder / fname, mmap_mode="r", allow_pickle=False)
            sigs = [signature(a) for a in x]
            hits = [k for sig in sigs for k in by_size["2.5mm"].get(sig, [])]
            counts[fname] = dict(rows=len(x), matched_rows=len(hits), distinct_people=len(set(hits)))
            counts[fname]["exact_rows_by_source_grid"] = {
                size: sum(sig in by_size[size] for sig in sigs) for size in sizes}
            if fname == "X.npy":
                for k in hits:
                    member[k].add(group)
        packs[group] = dict(arrays=counts, y_length=len(y), y_codes=np.unique(y).tolist())
    result = Counter()
    handoff = PRIVATE / "adni_task24.private.tsv"
    pending = handoff.with_suffix(".tmp")
    with pending.open("w") as file:
        w = csv.writer(file, delimiter="\t", lineterminator="\n")
        w.writerow(["fc_person", "frame_compatible_sessions", "diagnosis_same_candidate_date",
                    "exact_fc_pack_membership", "source_visit_verified", "task24_eligible", "reason"])
        for k, name in sorted(names.items()):
            d = sorted(dates[k])
            hits = [(date, dx) for date in d for dx in sorted(diagnoses.get((k, date), set()))]
            reason = ("no_subject_overlap" if k not in labeled else "no_exact_date" if not hits else
                      "requires_fc_export_to_session_provenance")
            result[reason] += 1
            w.writerow([name, "|".join(d), "|".join(date + "=" + dx for date, dx in hits), "|".join(sorted(member.get(k, set()))), 0, 0, reason])
    os.replace(pending, handoff)
    summary = dict(fc_people=len(names), unique_frame_compatible_date=sum(len(v) == 1 for v in dates.values()),
                   multiple_frame_compatible_dates=sum(len(v) > 1 for v in dates.values()), source_rows=source_counts,
                   clinical_people=len(labeled), unique_clinical_person_dates=len(diagnoses),
                   overlapping_people=len(labeled & names.keys()), exact_candidate_person_dates=sum(
                       (k, date) in diagnoses for k, ds in dates.items() for date in ds),
                   verified_labeled_fc=0, exact_edge_pack_checks=packs, distinct_pack_matches=len(member),
                   cross_pack_matches=sum(len(g)>1 for g in member.values()), reasons=dict(result))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
