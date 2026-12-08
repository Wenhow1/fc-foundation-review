"""Submit only task 39 tickets through AutoDL's existing dispatcher."""
import argparse
import json
import os
import tempfile
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/fc")
RUN = ROOT / "runs/task39"
ARMS = ("K1","K1P")
BUDGET_MIB = 3840


def register(arm,mode,reserve,requires):
    sys.path.insert(0,str(ROOT/"queue"))
    from submit import submit
    job=dict(id=f"t39-s45-{mode}-{arm}",priority="P3",reserve_mib=reserve,cwd=str(ROOT),
             argv=["env",f"CAP_MIB={reserve}","bash",str(ROOT/"ops/task39/auto.sh"),arm,mode],
             requires_file=str(requires) if requires else None,reference_seconds=None,
             pace_file=str(RUN/arm/"pace.json") if mode=="train" else None)
    path=ROOT/"queue/jobs"/(job["id"]+".json")
    gate=str(RUN/"s45_budget_verification.pending")
    if mode=="train" and path.exists():
        existing=json.loads(path.read_text())
        if requires and existing["requires_file"] is None:
            verified=BUDGET_MIB
            assert json.loads((RUN/arm/"measure.json").read_text())["reserve_mib"] <= verified
            assert existing=={**job,"requires_file":None,"reserve_mib":verified,
                              "argv":["env",f"CAP_MIB={verified}",*job["argv"][2:]]}
            return existing
        if requires is None and existing["requires_file"]==gate:
            cap=existing["reserve_mib"]
            assert existing=={**job,"requires_file":gate,"reserve_mib":cap,
                              "argv":["env",f"CAP_MIB={cap}",*job["argv"][2:]]}
            assert not Path(gate).exists()
            assert not any((ROOT/"queue"/state/path.name).exists() for state in ("receipts","active"))
            stat=path.stat()
            with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
                json.dump(job,f)
            os.utime(f.name,ns=(stat.st_atime_ns,stat.st_mtime_ns))
            os.replace(f.name,path)
    path=submit(job)
    assert json.loads(path.read_text())==job
    return job


def main(action,cap):
    receipt=[]
    if action=="measure":
        from verify39 import verify_cpu
        verify_cpu(RUN,ROOT/"ops/task39")
        # The second measurement stays pending until the first worker exits its update loop.
        for arm in ARMS:
            receipt.append(register(arm,action,cap,None if arm=="K1" else RUN/"K1/measure.json"))
        # Reserve queue order for both formal jobs after CPU acceptance. Only this
        # release's measured budgets unlock them. No task 38 file participates.
        gate=RUN/"s45_budget_verification.pending"
        assert not gate.exists()
        pending=[register(arm,"train",cap,gate) for arm in ARMS]
        (RUN/"staged_train_tickets.json").write_text(json.dumps(pending,indent=2))
    else:
        from verify39 import verify
        verify(RUN,ROOT/"ops/task39")
        calibration=json.loads((RUN/"calibration.json").read_text())
        assert calibration["steps"]==200 and min(calibration["lambda_func"],calibration["lambda_cont"])>0
        assert json.loads((RUN/"K1P/check.json").read_text())["records"][0]["parity"]==8
        for arm in ARMS:
            measured=json.loads((RUN/arm/"measure.json").read_text())
            assert measured["steps"]==32 and measured["reserve_mib"]>=measured["process_MiB"]
            if measured["reserve_mib"]>BUDGET_MIB:
                raise ValueError(f"{arm}: measured requirement exceeds authorized {BUDGET_MIB} MiB")
            receipt.append(register(arm,action,BUDGET_MIB,None))
    (RUN/(action+"_tickets.json")).write_text(json.dumps(receipt,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("measure","train"))
    p.add_argument("--cap",type=int,default=BUDGET_MIB)
    args=p.parse_args()
    main(args.action,args.cap)
