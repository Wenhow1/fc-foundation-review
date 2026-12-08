"""Collect only the two whitelisted aggregate files and verify their consistency."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path

OUT = "/root/autodl-tmp/fc/runs/task34/v4_probe_pairs/reports/v4_probe_pairs"
COUNTS = {"asd": 917, "adhd": 543, "sz_cobre": 127, "sz_ucla": 171, "sz_pooled": 298}
METRICS = ("AUROC", "balanced_accuracy")
SEEDS = (11, 12, 13)


def collect(remote, dest, partial):
    table_name, receipt_name = ("initial.tsv", "initial_receipt.json") if partial else ("paired.tsv", "verification.json")

    def fetch(name):
        return subprocess.check_output([remote, f"cat {OUT}/{name}"], timeout=30)

    receipt_data = fetch(receipt_name)
    receipt = json.loads(receipt_data)
    data = fetch(table_name)
    assert hashlib.sha256(data).hexdigest() == receipt["table_sha256"]
    records = list(csv.DictReader(io.StringIO(data.decode()), delimiter="\t"))
    pairs = {(f"V4_{s}", "FC") for s in SEEDS} | {(f"V4_{s}", f"C5_{s}") for s in SEEDS}
    pairs.update({("V4_mean", "FC"), ("V4_11", "V4_11_random")})
    if partial:
        pairs = {("V4_11", "FC"), ("V4_11", "C5_11")}
    expected = {(task, a, b) for task in COUNTS for a, b in pairs}
    assert {(r["task"], r["model"], r["reference"]) for r in records} == expected
    assert len(records) == len(expected) == receipt["rows"]
    columns = {"task","n","cases","atlas","pretrain_train","pretrain_validation","pretraining_exposure","model","reference","valid_draws"}
    columns.update(m + suffix for m in METRICS for suffix in ("","_ref","_delta","_low","_high"))
    for r in records:
        assert set(r) == columns and int(r["n"]) == COUNTS[r["task"]]
        assert int(r["valid_draws"]) == receipt["bootstrap_draws"] == 2000
        assert r["pretraining_exposure"] == "unlabeled"
        for m in METRICS:
            point, ref, diff, lo, hi = (float(r[m+s]) for s in ("","_ref","_delta","_low","_high"))
            assert 0 <= point <= 1 and 0 <= ref <= 1 and -1 <= lo <= hi <= 1
            assert math.isclose(diff, point-ref, abs_tol=1e-12)
    dest.mkdir(exist_ok=True, parents=True)
    (dest/"paired.tsv").write_bytes(data)
    (dest/"verification.json").write_bytes(receipt_data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote", help="SSH wrapper taking one server command")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    collect(args.remote, args.destination, args.partial)
