"""Run the fixed ONRC pilot in fresh scratch; promote only two verified views."""
import json
import os
from pathlib import Path

import participant
import queue28
from prepare import PRIVATE

row, = [r for r in json.loads((PRIVATE / "pilot.json").read_text())
        if r["dataset"] == "ABIDE-II" and r["site"] == "ONRC_2"]
assert row in json.loads((PRIVATE / "inventory.json").read_text())
base = PRIVATE / row["dataset"] / row["person"]
original = json.loads((base / "receipt.json").read_text())
if original["admitted"]:
    raise SystemExit("Pilot has already been admitted")
assert "11.8905 GB" in (base / "participant.log").read_text()
group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1].lstrip("/")
assert int((group / "memory.max").read_text()) == 18 * 2**30
assert (group / "memory.swap.max").read_text().strip() == "0"
assert len(os.sched_getaffinity(0)) == 4 and os.getpriority(os.PRIO_PROCESS, 0) == 19
trial = PRIVATE / "onrc_retry"
work = trial / row["dataset"] / row["person"]
work.mkdir(parents=True, exist_ok=False)
original_args = participant.arguments


def large_memory_args(record, directory, mode):
    args = original_args(record, directory, mode)
    pos = args.index("--mem_gb") + 1
    assert args[pos] == "9"
    args[pos] = "14"
    return args


participant.arguments = large_memory_args
participant.PRIVATE = queue28.PRIVATE = trial
result = queue28.run_one(row, wait_for_resources=False)
if set(result["admitted"]) != set(queue28.ATLASES):
    raise SystemExit("Retry pending; original receipt retained")
archive = base / "first_attempt"
archive.mkdir(exist_ok=True)
for name in ("receipt.json", "failure.private.txt", "participant.log"):
    src = base / name
    if src.exists() and not (archive / name).exists():
        os.link(src, archive / name)
for name in ["evidence.json"] + [a + ext for a in queue28.ATLASES for ext in (".fc.npy", ".timeseries.npy")]:
    os.replace(work / name, base / name)
result["retry_cpac_memory_gb"] = 14
queue28.atomic(base / "receipt.json", json.dumps(result))
queue28.PRIVATE = PRIVATE
queue28.publish(json.loads((PRIVATE/"inventory.json").read_text()), json.loads((PRIVATE/"pilot.json").read_text()))
print("Verified both atlases and updated task-28 admission", flush=True)
