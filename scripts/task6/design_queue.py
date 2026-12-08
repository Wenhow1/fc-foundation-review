"""Two bounded AutoDL lanes for the independently registered design phase."""
import argparse
import fcntl
import os
import time
from await_nosim import ROOT, inputs_ready, record, run_arm

LANES = {
    "reconstruction": [("Clean", "noSim"), ("Clean+ABCD","full"), ("Clean","sameAtlas")],
    "contrast": [("Clean","full"), ("Clean","noNodeMask"), ("Clean","full-4L")],
}

def main(lane):
    os.umask(0o077)
    root = ROOT / "queue-design" / lane
    root.mkdir(exist_ok=True, parents=True)
    lock = (root/"lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for cohort, arm in LANES[lane]:
        dest = root / (cohort+"_"+arm)
        while True:
            try:
                inputs_ready(cohort, design=True)
                state = run_arm(cohort, arm, dest, design=True)
            except Exception as exc:
                record(dest, f"{type(exc).__name__}: {exc}",cohort=cohort,arm=arm)
                raise
            record(dest,state,cohort=cohort,arm=arm)
            if state=="complete":
                break
            time.sleep(60)
    record(root,"complete")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lane",choices=LANES)
    main(ap.parse_args().lane)
