"""Retry only the 42 frozen ONRC resource failures after the first-pass snapshot."""
import collections
import fcntl
import json
import os
from pathlib import Path

import parallel28
import participant
import queue28
from prepare import PRIVATE

TRIAL = PRIVATE / "onrc42"
FROZEN = TRIAL / "roster.private.json"


def configure_worker(row):
    assert parallel28.LONG_BATCH and row["site"] == "ONRC_2"
    assert row in json.loads(FROZEN.read_text())
    queue28.PRIVATE = participant.PRIVATE = TRIAL
    original = participant.arguments

    def arguments(record, directory, mode):
        args = original(record, directory, mode)
        for flag, old, new in [("--mem_gb", "9", "14"), ("--n_cpus", "4", "8")]:
            index = args.index(flag) + 1
            assert args[index] == old
            args[index] = new
        return args
    participant.arguments = arguments


def run():
    os.umask(0o077)
    if (PRIVATE.parent / "abide2_fmriprep_only.json").is_file():
        raise SystemExit("ABIDE-II now uses fMRIPrep; the historical C-PAC retry queue is retired.")
    assert parallel28.LONG_BATCH
    lock = (PRIVATE / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inventory = json.loads((PRIVATE / "inventory.json").read_text())
    pilots = json.loads((PRIVATE / "pilot.json").read_text())
    assert len(inventory) == 931 and all(queue28.receipt_path(r).exists() for r in inventory)
    TRIAL.mkdir(exist_ok=True)
    if not FROZEN.exists():
        rows = []
        for row in inventory:
            if row["site"] != "ONRC_2" or row["dataset"] != "ABIDE-II":
                continue
            work = queue28.receipt_path(row).parent
            if not json.loads((work/"receipt.json").read_text())["admitted"]:
                assert "Insufficient resources available for job:" in (work/"participant.log").read_text()
                rows.append(row)
        assert len(rows) == 42
        queue28.atomic(FROZEN, json.dumps(rows))
    rows = json.loads(FROZEN.read_text())
    assert len(rows) == 42 and len({r["person"] for r in rows}) == 42
    assert all(r in inventory and r["site"] == "ONRC_2" for r in rows)

    def refresh(*unused):
        counts = collections.Counter()
        for row in rows:
            src = TRIAL / row["dataset"] / row["person"]
            if not (src/"receipt.json").exists():
                continue
            rec = json.loads((src/"receipt.json").read_text())
            counts["completed"] += 1
            counts["people_with_fc"] += bool(rec["admitted"])
            counts["views"] += len(rec["admitted"])
            dest = PRIVATE / row["dataset"] / row["person"]
            receipt = dest/"receipt.json"
            if not rec["admitted"] or json.loads(receipt.read_text()).get("batch") == "onrc42":
                continue
            if not (dest/"first_pass_receipt.json").exists():
                os.link(receipt,dest/"first_pass_receipt.json")
            files = ["evidence.json"] + [a + ext for a in rec["admitted"]
                                        for ext in (".timeseries.npy",".fc.npy")]
            for name in files:
                if not (dest/name).exists():
                    os.link(src/name,dest/name)
                assert (src/name).samefile(dest/name)
            queue28.atomic(receipt,json.dumps(dict(rec,batch="onrc42",retry_cpac_memory_gb=14)))
        queue28.PRIVATE = PRIVATE
        try:
            queue28.publish(inventory,pilots)
        finally:
            queue28.PRIVATE = TRIAL
        queue28.atomic(queue28.SUMMARY/"onrc42.json",json.dumps(dict(total=42,**counts))+"\n")

    refresh()
    parallel28.PRIVATE = TRIAL
    stats = {ds: {"batch_ready": ds == "ABIDE-II"} for ds in parallel28.DATASETS}
    parallel28.parallel_batch(rows, [], stats, os.sched_getaffinity(0), refresh)
    refresh()


if __name__ == "__main__":
    run()
