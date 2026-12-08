"""Aggregate ADNI2 same-visit feasibility, on the signed candidate roster only."""
import argparse
import json
from pathlib import Path
from collections import Counter
from cohorts import table, read_index


def audit(root,source):
    ids={r["id"] for r in read_index(root) if r["dataset"]=="ADNI2" and "Power264" in r["atlases"]}
    visits=set()
    for p in sorted((source/"raw-bids/ADNI_otherscan").glob("*/participants*.tsv")):
        for row in table(p,"\t"):
            visits.add((row["participant_id"],row["session_id"],row["dx"]))
    raw={pid:{f.parent.parent.name for f in (source/"raw-bids/ADNI_all"/pid).glob("ses-*/func/*task-rest*bold.json")} for pid in ids}
    overlap={pid for pid,_,_ in visits}&ids
    return dict(eligible_fc_people=len(ids),diagnostic_person_visit_dx=len(visits),
                diagnoses=dict(Counter(dx for _,_,dx in visits)),exact_person_matches=len(overlap),
                same_raw_visit_matches=sum(date in raw[pid] for pid,date,_ in visits if pid in ids),
                fc_filename_has_visit=sum(any("ses-" in p.name for p in (source/"fmri/Power/processed_corr_mat").glob("*"+pid+"*.npy")) for pid in ids),
                rest_candidate_visits_per_person=dict(Counter(len(v) for v in raw.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("source",type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.root,args.source),indent=2))
