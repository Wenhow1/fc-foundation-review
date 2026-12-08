"""School launcher for *new* domains only. Refuse a partial W/agreement release."""

import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path.cwd()
EARLIEST = datetime(2026, 11, 24, tzinfo=ZoneInfo("Asia/Singapore")).timestamp()


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def verify_release():
    state = read(ROOT / "inputs_status.json")
    if state["phase"] != "complete":
        return None, "unthresholded_ALE_W_agreement_" + state["phase"]
    series = rows(ROOT / "aggregate/domain_agreement.tsv")
    expected = {r["domain"] for r in rows(ROOT / "ops/mapping.tsv")}
    new = {
        r["domain"] for r in rows(ROOT / "ops/mapping.tsv") if r["legacy_key"] == "NA"
    }
    assert len(series) == len(expected) == 59 and len(new) == 47
    assert set(state["completed_new"]) == new and not state["errors"]
    assert {r["domain"] for r in series} == expected
    binding = read(ROOT / "aggregate/W_full/index.json")
    assert len(binding) == 26
    axes = {r["domain"] if r["legacy_key"] == "NA" else r["legacy_key"] for r in series}
    checked = set()
    for rec in binding.values():
        p = ROOT / "aggregate/W_full" / rec["file"]
        if p not in checked:
            assert hashlib.sha256(p.read_bytes()).hexdigest() == rec["sha256"]
            with np.load(p) as z:
                assert set(z["domains"].tolist()) == axes
                assert z["raw"].shape == z["positive_l1"].shape == (59, rec["columns"])
            checked.add(p)
    order = []
    for r in series:
        d = r["domain"]
        key = (d if d in new else r["legacy_key"]).replace("/", "_")
        base = ROOT if d in new else ROOT.parent / "task35_sleuth"
        count = int(r["matched_experiments"])
        assert (base / "private" / key / "ALE_stat.nii.gz").is_file()
        assert (
            read(base / "private" / key / "result.json")["matched_experiments"] == count
        )
        assert r["status"] in ("已有正式结果", "新增已计算")
        if d in new:
            order.append({"domain": d, "matched_experiments": count})
    return sorted(order, key=lambda x: (-x["matched_experiments"], x["domain"])), None


def main():
    os.umask(0o077)
    guard = (ROOT / "newfwe.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from cluster import atomic

    done, errors = [], {}

    def status(phase, current=None):
        atomic(
            ROOT / "fwe_new_status.json",
            dict(
                phase=phase,
                current=current,
                finished=done,
                errors=errors,
                order_by="matched_experiments_desc_then_domain",
                earliest_singapore="2026-11-24 00:00",
                updated_unix=time.time(),
            ),
        )

    order = None
    while order is None:
        try:
            order, waiting = verify_release()
        except (AssertionError, OSError, ValueError, KeyError) as exc:
            waiting = "waiting_for_verified_release_" + type(exc).__name__
        if order is None:
            status(waiting)
            time.sleep(60)
    atomic(ROOT / "new_fwe_order.json", order)
    while time.time() < EARLIEST or not read(ROOT / "status.json")["phase"].startswith(
        "complete"
    ):
        status("waiting_for_low_priority_window_and_original_FWE")
        time.sleep(60)
    for item in order:
        d = item["domain"]
        key = d.replace("/", "_")
        status("cluster_fwe", d)
        with (ROOT / "logs" / ("fwe_" + key + ".log")).open("a") as f:
            code = subprocess.run(
                [sys.executable, "-u", str(ROOT / "ops/cluster.py"), key],
                stdout=f,
                stderr=f,
            ).returncode
        if code:
            errors[d] = "see per-domain log"
        else:
            done.append(d)
    status("complete_with_pending" if errors else "complete")


if __name__ == "__main__":
    main()
