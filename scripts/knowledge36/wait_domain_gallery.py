"""Compute the 59-way gallery once all 59 unthresholded domain maps exist."""

import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

root = Path.cwd()
out = root / "aggregate/domain_gallery_59"
task35 = root.parent / "task35_wv1"


def status(phase, **details):
    p = root / "domain_gallery_59_status.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(dict(phase=phase, updated_unix=time.time(), **details), indent=2)
    )
    tmp.replace(p)


def main():
    os.umask(0o077)
    lock = (root / "domain_gallery_59.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        with (task35 / "aggregate/domain_agreement.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        assert len(rows) == len({r["domain"] for r in rows}) == 59
        n = sum(r["status"] in ("已有正式结果", "新增已计算") for r in rows)
        if n == 59:
            break
        status("waiting_for_59_unthresholded_maps", available=n, total=59)
        time.sleep(60)
    status("running")
    proc = subprocess.run(
        ["bash", "ops/run36.sh", "domain_gallery/domain_gallery", "59"]
    )
    if proc.returncode:
        status("failed", exit_code=proc.returncode)
        raise SystemExit(proc.returncode)
    with (out / "per_domain.tsv").open() as f:
        checked = list(csv.DictReader(f, delimiter="\t"))
    assert len(checked) == 59 and all(int(r["n"]) == 59 for r in checked)
    status("complete", available=59, folder=str(out))


if __name__ == "__main__":
    main()
