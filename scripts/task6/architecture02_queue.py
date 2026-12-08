"""AutoDL bounded queue for the three design-Clean comparisons and frozen probes."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from architecture02_models import ARMS

ROOT = Path(__file__).resolve().parent
OPS = ROOT / "architecture-queue"


def record(path, **values):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(time=time.time(), **values), allow_nan=False) + "\n")
    temp.replace(path)


def free_mib():
    return int(subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())


def receipts(arm, mode):
    return ROOT / mode / "design-region-v1/design-clean" / (arm + "-b16-w0.1")


def train(arm, directory):
    complete = receipts(arm, "train") / "done.json"
    if complete.exists() and json.loads(complete.read_text())["updates"] == 4660:
        return
    def invoke(mode, budget, *more):
        record(directory / "state.json", phase=mode, arm=arm, budget_mib=budget)
        with (directory / "run.log").open("a") as log:
            subprocess.run(["bash", str(ROOT / "v2_run.sh"), mode, "--cohort", "design-clean",
                            "--arm", arm, "--batch", "16", *more], stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, V2_GPU_BUDGET_MIB=str(budget)), check=True)

    for epoch in (1, 2):
        invoke("smoke", 0, "--through", str(epoch))
        state = receipts(arm, "smoke")
        history = json.loads((state / "metrics.json").read_text())
        if len(history) < epoch or history[epoch-1]["updates"] != epoch or not (state / "best.pt").is_file():
            raise ValueError("Cross-epoch smoke receipt incomplete")
    peak_path = receipts(arm, "measure") / "peak.json"
    if not peak_path.exists():
        while free_mib() < 12288 + 2048:
            record(directory / "state.json", phase="waiting_measurement", arm=arm)
            time.sleep(30)
        invoke("measure", 12288)
    peak = json.loads(peak_path.read_text())
    if peak["batch"] != 16 or len(peak["nodes"]) != 32:
        raise ValueError("Largest-atlas peak measurement incomplete")
    budget = math.ceil(peak["peak_reserved"] / 2**20 * 1.25) + 1536
    if budget > 12288:
        raise ValueError(f"Measured budget {budget} MiB exceeds the concurrent allocation")
    while free_mib() < budget + 2048 or shutil.disk_usage(ROOT).free < 10 * 2**30:
        record(directory / "state.json", phase="waiting_capacity", arm=arm, budget_mib=budget)
        time.sleep(30)
    invoke("train", budget)
    if json.loads(complete.read_text())["updates"] != 4660:
        raise ValueError("Formal run lacks the signed E20 completion")


def classify(arm, directory):
    state = directory / "state.json"
    while not (receipts(arm, "train") / "done.json").exists():
        training = OPS / "train" / arm / "state.json"
        if training.exists() and json.loads(training.read_text())["phase"] == "failed":
            raise RuntimeError("Pretraining failed; readout not started")
        record(state, phase="waiting_E20", arm=arm)
        time.sleep(45)
    from v2_release import file_sha
    job = ROOT.parent / ("task6-dev20-" + arm)
    if (job / "ops/status.json").exists() and json.loads((job / "ops/status.json").read_text())["state"] == "complete":
        return
    record(state, phase="frozen_cpu_readout", arm=arm)
    env = dict(os.environ, FC_DEV20_VARIANT=arm,
               FC_DEV20_CHECKPOINT_SHA=file_sha(receipts(arm, "train") / "epoch_020.pt"))
    with (directory / "run.log").open("a") as log:
        subprocess.run(["nice", "-n", "17", sys.executable, "-u", str(ROOT / "readout/dev20_cpu.py"),
                        "--job", str(job), "--threads", "1"], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=("train", "readout"))
    args = parser.parse_args()
    os.umask(0o077)
    location = OPS / args.lane
    location.mkdir(parents=True, exist_ok=True)
    with (location / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failed = []
        for arm in ARMS:
            directory = location / arm
            directory.mkdir(exist_ok=True)
            record(location / "state.json", phase="active", arm=arm, failed=failed)
            try:
                if args.lane == "train":
                    train(arm, directory)
                else:
                    classify(arm, directory)
            except Exception as error:
                failed.append(arm)
                record(directory / "state.json", phase="failed", arm=arm, error=str(error))
                continue
            record(directory / "state.json", phase="complete", arm=arm)
        record(location / "state.json", phase="failed_units" if failed else "complete", failed=failed)

if __name__ == "__main__":
    main()
