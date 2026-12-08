"""Low-priority single-worker queue. Private participant receipts are the commit point."""
import argparse
import csv
import fcntl
import io
import json
import os
import shutil
import statistics
import time
from collections import Counter
from pathlib import Path

from extract import derivative, digest, extract
from participant import IMAGE_MANIFEST, preprocess
from prepare import PRIVATE, TASK

DATASETS = ("ABIDE-II", "SRPBS-SZ")
ATLASES = ("AAL116", "CC200")
HISTORICAL = {"ABIDE-II": 693, "SRPBS-SZ": 245}
SUMMARY = TASK / "aggregate"


def atomic(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    os.replace(temp, path)


def receipt_path(row):
    return PRIVATE / row["dataset"] / row["person"] / "receipt.json"


def resource_wait():
    while True:
        fields = Path("/proc/meminfo").read_text().splitlines()
        mem = int(next(l for l in fields if l.startswith("MemAvailable:")).split()[1]) / 1024**2
        free = shutil.disk_usage(PRIVATE).free / 1024**3
        if mem >= 14 and free >= 48 and os.getloadavg()[0] < .75 * os.cpu_count():
            return
        time.sleep(60)


def run_one(row, wait_for_resources=True, before_commit=None):
    target = receipt_path(row)
    if target.exists():
        return json.loads(target.read_text())
    work = target.parent
    work.mkdir(parents=True, exist_ok=True)
    if wait_for_resources:
        resource_wait()
    start = time.monotonic()
    out = work / "out"
    try:
        if not row["json"]:
            raise ValueError("missing matching scan sidecar")
        # Retain completed preprocessing across recoverable extraction failures.
        marker = work / "preprocessed.ok"
        if not marker.exists():
            preprocess(row)
        bold = derivative(work)
        if not marker.exists():
            marker.touch()
        evidence = {"source_bold": str(bold.relative_to(work)), "bold_sha256": digest(bold),
                    "sidecar": json.loads(bold.with_name(bold.name[:-7] + ".json").read_text())}
        tr = json.loads((work / "scan.json").read_text())["RepetitionTime"]
        for atlas in ATLASES:
            try:
                evidence[atlas] = extract(bold, work, atlas, tr)
            except ValueError as exc:
                evidence[atlas] = {"failed": str(exc)}
        atomic(work / "evidence.json", json.dumps(evidence))
        passed = [a for a in ATLASES if "median_row_r" in evidence[a]]
        result = dict(seconds=time.monotonic()-start, admitted=passed,
                      image_manifest=IMAGE_MANIFEST, pipeline_sha256=digest(TASK / "code/pipeline.yml"))
        if not passed:
            result["error"] = "both_atlases_failed"
        if before_commit is not None:
            before_commit()
        atomic(target, json.dumps(result))
        # Only our own recomputable working products. Keep inputs, FC, TS and evidence.
        if len(passed) == len(ATLASES) and out.is_dir() and not out.is_symlink():
            shutil.rmtree(out)
    except Exception as exc:
        result = dict(seconds=time.monotonic()-start, admitted=[], error=type(exc).__name__)
        atomic(work / "failure.private.txt", str(exc))
        if before_commit is not None:
            before_commit()
        atomic(target, json.dumps(result))
    return result


def publish(records, pilots):
    SUMMARY.mkdir(exist_ok=True)
    views = io.StringIO()
    vw = csv.writer(views, delimiter="\t", lineterminator="\n")
    vw.writerow(["dataset", "person", "atlas", "fc", "timeseries", "evidence", "coordinate_table"])
    table = io.StringIO()
    w = csv.writer(table, delimiter="\t", lineterminator="\n")
    w.writerow("dataset source_atlas v2_atlas candidate_people candidate_views rule status released_people released_views coordinate_table".split())
    stats = {}
    for dataset in DATASETS:
        group = [r for r in records if r["dataset"] == dataset]
        pilot_ids = {r["person"] for r in pilots if r["dataset"] == dataset}
        done = {r["person"]: json.loads(receipt_path(r).read_text()) for r in group if receipt_path(r).is_file()}
        counts = Counter(a for result in done.values() for a in result["admitted"])
        for person, result in sorted(done.items()):
            for atlas in result["admitted"]:
                work = PRIVATE / dataset / person
                fc, ts = work / (atlas + ".fc.npy"), work / (atlas + ".timeseries.npy")
                if not (fc.is_file() and ts.is_file() and (work / "evidence.json").is_file()):
                    raise ValueError("released view is missing an artifact")
                vw.writerow([dataset, person, atlas, fc, ts, work / "evidence.json",
                             f"configs/coordinates/ABIDE_{atlas}.tsv"])
        attempts = [v for k, v in done.items() if k in pilot_ids]
        completed = [v for v in attempts if v["admitted"]]
        times = [v["seconds"] for v in completed]
        demonstrated = {a for v in completed for a in v["admitted"]}
        ready = len(attempts) == 5 and demonstrated == set(ATLASES)
        stats[dataset] = dict(same_session_candidates=len(group), attempted=len(done),
                              released_by_atlas={a: counts[a] for a in ATLASES},
                              pilot_attempted=len(attempts), pilot_with_fc=len(completed),
                              pilot_completed_both=sum(len(v["admitted"]) == 2 for v in completed),
                              batch_ready=ready)
        if ready:
            stats[dataset].update(successful_pilot_seconds=times, mean_seconds=statistics.mean(times),
                                  estimated_serial_hours=len(group) * statistics.mean(times) / 3600)
        for a in ATLASES:
            w.writerow([dataset, a, a, HISTORICAL[dataset], HISTORICAL[dataset], "A",
                        "admit" if counts[a] else "pending", counts[a], counts[a], f"configs/coordinates/ABIDE_{a}.tsv"])
    atomic(PRIVATE / "released_views.private.tsv", views.getvalue())
    atomic(SUMMARY / "admission.tsv", table.getvalue())
    atomic(SUMMARY / "progress.json", json.dumps(stats, indent=2)+"\n")
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--parallel", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    lock = (PRIVATE / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:4])
    if os.getpriority(os.PRIO_PROCESS, 0) < 15:
        os.nice(15-os.getpriority(os.PRIO_PROCESS, 0))
    records = json.loads((PRIVATE / "inventory.json").read_text())
    pilots = json.loads((PRIVATE / "pilot.json").read_text())
    stats = publish(records, pilots)
    if args.summary_only:
        return
    groups = {d: [r for r in pilots if r["dataset"] == d] for d in DATASETS}
    for i in range(5):
        for group in groups.values():
            if i < len(group) and not receipt_path(group[i]).is_file():
                run_one(group[i])
                stats = publish(records, pilots)
    if args.parallel:
        from parallel28 import parallel_batch
        parallel_batch(records, pilots, stats, allowed)
        return
    # Batch entry and ETA are independent for each cohort.
    for d in DATASETS:
        if stats[d]["batch_ready"]:
            for r in records:
                if r["dataset"] == d and r not in pilots:
                    run_one(r)
                    publish(records, pilots)


if __name__ == "__main__":
    main()
