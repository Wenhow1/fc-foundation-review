"""Dispatch the six approved V2 arms after their full FC release is consumable."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from v2_train import Clean, ROOT, dump
from v2_release import GEOMETRY
from v2_model import geometry


ARMS = [("Clean", a) for a in ("noSim", "full", "noNodeMask", "sameAtlas", "full-4L")]
ARMS.append(("Clean+ABCD", "full"))
QUEUE = ROOT / "queue-2216"


def record(directory, state, **details):
    directory.mkdir(exist_ok=True, parents=True)
    dump(directory / "status.json", dict(state=state, time=time.time(), **details))


def gpu_free():
    line = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()[0]
    return int(line)


def inputs_ready(name, design=False):
    data = Clean()
    data.use_double_holdout(name,design=design)
    for cell in {data.rows[k]["dataset"] + "/" + a for k in data.train
                 for a in data.rows[k]["atlases"]}:
        geometry(GEOMETRY.get(cell, cell))


def run_arm(name, arm, dest, design=False):
    cohort = "double-holdout" if name == "Clean" else "clean-abcd"
    if design:
        cohort = "design-clean" if name=="Clean" else "design-abcd"
    tag = arm + ("-b16-w0" if arm == "noSim" else "-b16-w0.1")
    saved = Path("design-region-v1" if design else "release-2216") / cohort / tag
    if (ROOT / "train" / saved / "done.json").is_file():
        return "complete"
    if arm != "noSim":
        method = "region" if design else "bn"
        proof = json.loads((ROOT / "anticollapse" / method / "run/done.json").read_text())
        if proof["step"] != 400 or not proof["passes_diagnostic"]:
            return "waiting for BN diagnostic"
    if shutil.disk_usage(ROOT).free < 10 * 2**30:
        return "waiting for checkpoint space"
    prefix = ["bash", str(ROOT / "v2_run.sh")]
    options = ["--arm", arm, "--batch", "16", "--cohort", cohort]

    def invoke(mode, budget, *more):
        env = dict(os.environ, V2_GPU_BUDGET_MIB=str(budget))
        record(dest, mode, cohort=name, arm=arm, batch=16)
        with (dest / "run.log").open("a") as log:
            subprocess.run(prefix + [mode] + options + list(more), env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    for end in ("1", "2"):
        invoke("smoke", 0, "--through", end)
    peak_file = ROOT / "measure" / saved / "peak.json"
    if not peak_file.exists():
        # Bound the short measurement to current free memory, including the context.
        test_budget = min(14000, gpu_free() - 512)
        if test_budget < 4096:
            return "waiting for measurement capacity"
        invoke("measure", test_budget)
    peak = json.loads(peak_file.read_text())
    assert peak["batch"] == 16 and len(peak["nodes"]) == 32
    budget = int(peak["peak_reserved"] / 2**20 * 1.25) + 1536
    if gpu_free() < budget + 512:
        return "waiting for measured GPU capacity"
    invoke("train", budget)
    if not (ROOT / "train" / saved / "done.json").is_file():
        raise RuntimeError("Training returned without a completion receipt")
    return "complete"


def wait():
    os.umask(0o077)
    QUEUE.mkdir(exist_ok=True)
    if (QUEUE / "deferred.txt").exists():
        record(QUEUE, "awaiting final architecture selection and approved ABIDE-II inputs")
        return
    legacy = ROOT / "nosim4501"
    legacy.mkdir(exist_ok=True)
    lock = (legacy / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        verified = {}
        states = {}
        for cohort, arm in ARMS:
            key = cohort + "_" + arm
            dest = QUEUE / key
            try:
                if cohort not in verified:
                    try:
                        inputs_ready(cohort)
                        verified[cohort] = None
                    except (OSError, ValueError, KeyError) as exc:
                        verified[cohort] = str(exc)
                state = verified[cohort] or run_arm(cohort, arm, dest)
            except Exception as exc:
                state = f"{type(exc).__name__}: {exc}"
            states[key] = state
            record(dest, state, cohort=cohort, arm=arm, batch=16)
            if arm == "noSim":
                record(legacy, state, requested=4501, batch=16, lambda_sim=0)
        record(QUEUE, "complete" if all(v == "complete" for v in states.values()) else "active",
               arms=states)
        if all(v == "complete" for v in states.values()):
            return
        time.sleep(180)


if __name__ == "__main__":
    wait()
