"""Capture the first 12 hours of the four-slot school pool without touching imaging data."""
from collections import Counter
import json
import os
from pathlib import Path
import statistics
import time

BASE=Path(__file__).resolve().parent.parent
ROOT=BASE/"v21_0_1"
DEST=BASE/"oom30/design-throughput"
GIB=2**30


def write(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2))
    tmp.replace(path)


def snapshot():
    flags=json.loads((ROOT/"prep_status.json").read_text())
    roster=json.loads((BASE.parent/"task6/split-2216/Clean.json").read_text())["people"]
    ids={int(p.split("/")[1]) for p in roster if p.startswith("ABIDE-II/")}
    assert len(ids)==784
    done={int(x.parent.name[4:]) for x in (ROOT/"private").glob("sub-*/prep_receipt.json")} & ids
    return dict(time=time.time(),done_dev=len(done),queue_done=flags["completed"],active=flags["active"],
                review=flags["review"],effective_slot_cap=flags["max_parallel"])


def run():
    os.umask(0o077); DEST.mkdir(exist_ok=True)
    log=DEST/"samples.jsonl"
    rows=[json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    while not (DEST/"summary.json").exists():
        row=snapshot()
        with log.open("a") as out:out.write(json.dumps(row)+"\n")
        rows.append(row)
        hours=(row["time"]-rows[0]["time"])/3600
        if hours>=12:
            delta=row["done_dev"]-rows[0]["done_dev"]
            profiles=[]
            for p in (ROOT/"private").glob("sub-*/resource.json"):
                if rows[0]["time"]<=p.stat().st_mtime<=row["time"] and (p.parent/"prep_receipt.json").exists():
                    profiles.append(json.loads(p.read_text()))
            write(DEST/"summary.json",dict(duration_hours=hours,completed_development=delta,
                 development_per_day=24*delta/hours,remaining_development=784-row["done_dev"],
                 prep_days_at_observed_rate=(784-row["done_dev"])*hours/24/delta if delta else None,
                 max_active=max(r["active"] for r in rows),sampled_active_histogram=dict(Counter(r["active"] for r in rows)),
                 newly_flagged_for_review=row["review"]-rows[0]["review"],resource_profiles=len(profiles),
                 median_case_minutes=statistics.median(p["seconds"] for p in profiles)/60 if profiles else None,
                 max_case_peak_gib=max((p["peak_gib"] for p in profiles),default=None)))
            return
        time.sleep(300)


if __name__=="__main__":run()
