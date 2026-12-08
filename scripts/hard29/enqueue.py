"""Submit to the existing dispatcher only; all work including the reference audit runs at P3."""
import json
import sys
from pathlib import Path

FC=Path("/root/autodl-tmp/fc")
sys.path.insert(0,str(FC/"queue"))
from submit import submit

op=FC/"ops/task29_hard"
run=FC/"runs/task29_hard"
assert (run/"cpu.json").is_file()
for arm in ("H1","H2","reference"):
    reference=arm=="reference"
    job=dict(id="t29-hard-"+arm,priority="P3",reserve_mib=5120,cwd=str(FC),
        requires_file=str(run/("release_reference.json" if reference else "cpu.json")),
        argv=["/bin/bash",str(op/"run.sh"),"reference"] if reference else ["/bin/bash",str(op/"run.sh"),"experiment","formal",arm],
        pace_file=None if reference else str(run/arm/"pace.json"),reference_seconds=None)
    print(submit(job))
