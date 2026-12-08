"""Run one additional AutoDL lane, gated by matched e2/e3 recovery measurements."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from repair_probe import classify_repair


def load(path):
    return json.loads(path.read_text())


def write(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(path)


class NumericalFailure(RuntimeError):
    """The worker explicitly detected a nonfinite training gradient."""


def lock_held(path):
    try:
        with path.open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


class Lane:
    def __init__(self, original, code, output):
        self.original = original
        self.code = code
        self.output = output
        self.ops = output / "ops"
        self.runs = output / "train"

    def status(self, state, **detail):
        record = dict(time=time.time(), state=state, **detail)
        write(self.ops / "status.json", record)
        print(json.dumps(record), flush=True)

    def launch(self, name, args, extra=None):
        env = dict(os.environ, FC_V2_SMOKE_ROOT=str(self.output / "smoke-parents"))
        env.update(extra or {})
        with (self.ops / (name + ".log")).open("a+b") as log:
            start = log.tell()
            result = subprocess.run(["bash", str(self.code / "v2_run.sh"), *args], env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                log.seek(max(start, log.seek(0, os.SEEK_END) - 8192))
                tail = log.read().decode(errors="replace").lower()
                if args[0] == "train" and "total norm of order" in tail and "non-finite" in tail:
                    raise NumericalFailure(f"{name} reported a nonfinite gradient; inspect {log.name}")
                result.check_returncode()

    def wait_for_worker(self):
        # A killed supervisor may leave a healthy training, smoke or measurement child.
        # Check its exact worker argv as well as flock; the process can precede run.lock.
        entries = {str(self.code / n) for n in ("v2_train.py", "v2_device.py", "v2_run.sh")}
        deadline = time.monotonic() + 24 * 3600
        while True:
            workers = []
            for path in Path("/proc").glob("[0-9]*/cmdline"):
                try:
                    argv = path.read_bytes().decode(errors="replace").split("\0")
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
                if entries.intersection(argv[1:4]):
                    workers.append(path.parent.name)
            paths = [path for root in (self.runs, self.output / "smoke-parents", self.output / "smoke-repairs")
                     for path in root.glob("**/run.lock")]
            paths.extend((self.code / "measure").glob("**/with-repair-probe/run.lock"))
            locks = [str(path) for path in paths if lock_held(path)]
            if not workers and not locks:
                return
            self.status("waiting_for_existing_worker", pids=workers, locks=locks)
            if time.monotonic() >= deadline:
                raise TimeoutError("existing repair worker still active; inspect its progress")
            time.sleep(15)

    @staticmethod
    def tag(arm, batch):
        return f"{arm}-b{batch}-w" + ("0" if arm == "noSim" else "0.1")

    def admit(self, budget, label):
        # Both old measure wrappers and this lane serialize short measurements
        # with the same host lock. Training never holds that measurement lock.
        deadline = time.monotonic() + 2 * 3600
        while True:
            apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits"], text=True)
            caps, used = [], 0
            training = 0
            for row in apps.splitlines():
                pid, memory = (v.strip() for v in row.split(","))
                proc = Path("/proc") / pid
                try:
                    argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
                    if str(self.original / "v2_device.py") not in argv:
                        continue
                    env = (proc / "environ").read_bytes().split(b"\x00")
                    cap = next((int(v.split(b"=", 1)[1]) for v in env if v.startswith(b"V2_GPU_BUDGET_MIB=")), None)
                    if cap is None:
                        raise ValueError(f"missing GPU budget for original worker {pid}")
                except (FileNotFoundError, ProcessLookupError):
                    continue
                caps.append(cap)
                used += int(memory) if memory.isdigit() else 0
                training += int("train" in argv)
            live_lanes = sum(lock_held(self.original / "queue-design" / lane / "lock")
                             for lane in ("contrast", "reconstruction"))
            # A free lock on a finished or orphaned controller reserves no future
            # launches, but an actual orphan GPU process still retains its live cap.
            planned = sum(caps)
            switching = live_lanes >= 2 and training == 0
            if live_lanes:
                measured = [math.ceil(load(path)["peak_reserved"] / 2**20 * 1.25) + 1536
                            for path in (self.original / "measure/design-region-v1").glob("*/*/peak.json")]
                other_cap = max([*measured, *[c for c in caps if c != 14000], 0])
                planned = max(planned, 14000 + (other_cap if live_lanes >= 2 else 0))
            free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                "--format=csv,noheader,nounits"], text=True).splitlines()[0])
            retained = max(0, planned - used)
            disk = shutil.disk_usage(self.output).free / 2**30
            if not switching and free - retained >= budget + 512 and disk >= 25:
                return
            self.status("waiting_for_resources", next=label, free_mib=free, budget_mib=budget,
                        retained_mib=retained, old_lanes_switching=switching, disk_gib=disk)
            if time.monotonic() >= deadline:
                raise TimeoutError("resource admission timed out; no model result")
            time.sleep(30)

    def prepare(self, arm, decoder):
        name = f"{arm}-half-{decoder}"
        opts = ["--cohort", "design-clean", "--arm", arm]
        smoke_dir = self.output / "smoke-repairs" / name
        parent = (self.output / "smoke-parents" / "available-only/design-region-v1/design-clean" /
                  self.tag(arm, 1) / "epoch_001.pt")
        if not parent.is_file():
            self.launch("smoke-parent-" + arm, ["smoke", *opts, "--available-smoke",
                        "--batch", "1", "--through", "1"])
        smoke_args = ["smoke", *opts, "--available-smoke", "--batch", "1", "--through", "2",
                      "--repair-from", str(parent), "--repair-parent-sha256",
                      hashlib.sha256(parent.read_bytes()).hexdigest(), "--lr-factor", ".5",
                      "--repair-root", str(smoke_dir.parent), "--repair-name", name,
                      "--repair-decoder", decoder]
        proof = self.ops / (name + "-smoke.json")
        if not proof.is_file():
            self.status("cpu_resume_smoke", arm=arm, decoder=decoder)
            self.launch(name + "-smoke", smoke_args)
            self.launch(name + "-smoke", smoke_args)
            rows = load(smoke_dir / "metrics.json")
            done = load(smoke_dir / "done.json")
            if (len(rows) != 2 or rows[-1]["updates"] != 4 or done["epoch"] != 2 or
                    not math.isclose(rows[-1]["lr_first"], .0000625) or
                    not (smoke_dir / "last.pt").samefile(smoke_dir / "epoch_002.pt")):
                raise ValueError("repair CPU resume failed step, score, or checkpoint checks")
            write(proof, dict(epoch=2, updates=4, lr_first=rows[-1]["lr_first"],
                              validation_n=rows[-1]["validation_n"], val_recon=rows[-1]["val_recon"]))
        peak = (self.code / "measure/design-region-v1/design-clean" /
                self.tag(arm, 16) / "with-repair-probe/peak.json")
        if not peak.exists():
            self.admit(6144, "measurement " + arm)
            self.status("gpu_peak_measurement", arm=arm)
            self.launch(name + "-measure", ["measure", *opts, "--batch", "16", "--with-repair-probe"],
                        {"V2_GPU_BUDGET_MIB":"6144"})
        meter = load(peak)
        if meter["batch"] != 16 or len(meter["nodes"]) != 32 or not meter["probe"]["finite"]:
            raise ValueError("incomplete GPU budget measurement")
        budget = math.ceil(meter["peak_reserved"] / 2**20 * 1.25) + 1536
        return name, budget

    def train(self, arm, decoder, through):
        name, budget = self.prepare(arm, decoder)
        folder = self.runs / name
        metrics = folder / "metrics.json"
        rows = load(metrics) if metrics.is_file() else []
        if len(rows) >= through:
            if not (folder / f"epoch_{through:03}.pt").is_file():
                raise ValueError("missing corresponding repair checkpoint")
            if through != 20 or self.final_receipt(folder, rows):
                return rows
            # Resume the normal worker. With last at epoch 20 it only reconciles
            # the history and emits its own done receipt; never synthesize one here.
        parent = self.original / "train/design-region-v1/design-clean" / self.tag(arm,16) / "epoch_001.pt"
        self.admit(budget, name)
        self.status("gpu_training", arm=arm, decoder=decoder, through=through, budget_mib=budget,
                    run=str(folder), log=str(self.ops / (name + "-train.log")))
        self.launch(name + "-train", ["train", "--cohort", "design-clean", "--arm", arm,
                     "--batch", "16", "--through", str(through), "--lr-factor", ".5",
                     "--repair-from", str(parent), "--repair-root", str(self.runs),
                     "--repair-name", name, "--repair-decoder", decoder],
                    {"V2_GPU_BUDGET_MIB":str(budget)})
        rows = load(metrics)
        if len(rows) < through or not (folder / f"epoch_{through:03}.pt").is_file():
            raise RuntimeError("training exited before the requested epoch")
        if through == 20 and not self.final_receipt(folder, rows):
            raise RuntimeError("missing final training receipt")
        return rows

    @staticmethod
    def final_receipt(folder, rows):
        path = folder / "done.json"
        if not path.exists():
            return False
        done = load(path)
        if (len(rows) != 20 or rows[-1]["epoch"] != 20 or done["epoch"] != 20 or
                done["updates"] != rows[-1]["updates"] or done["config"] != load(folder / "lineage.json") or
                not (folder / "last.pt").samefile(folder / "epoch_020.pt")):
            raise ValueError("final receipt, metrics, lineage or last checkpoint disagree")
        return True

    def attempt(self, label, operation, attempts=2):
        for count in range(1, attempts + 1):
            try:
                self.wait_for_worker()
                return operation()
            except NumericalFailure as exc:
                self.status("numerical_failure", stage=label, reason=str(exc))
                return "divergence"
            except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError) as exc:
                self.status("infrastructure_failure", stage=label, attempt=count, reason=str(exc))
                if count < attempts:
                    time.sleep(30)
        return "infrastructure_failure"

    def pilot(self, arm, decoder):
        rows = self.train(arm, decoder, 3)
        decision = classify_repair(rows)
        evidence = {**decision, "arm":arm, "decoder":decoder, "epochs":rows[1:3], "time":time.time()}
        write(self.ops / f"{arm}-{decoder}-decision.json", evidence)
        return decision["status"]

    def run(self):
        decoder = "tanh"
        decision = self.attempt("noSim pilot", lambda: self.pilot("noSim", decoder))
        if decision == "saturation":
            decoder = "linear"
            decision = self.attempt("noSim pilot", lambda: self.pilot("noSim", decoder))
        if decision != "pass":
            self.status("review_training_result", arm="noSim", decoder=decoder, decision=decision)
            return
        # Check the matched control promptly; complete the recovered arm even
        # if the matching control does not qualify for a 20-epoch continuation.
        control = self.attempt("full pilot", lambda: self.pilot("full", decoder), attempts=1)
        repaired = self.attempt("noSim completion", lambda: self.train("noSim", decoder, 20))
        if isinstance(repaired, str):
            self.status("review_training_result", arm="noSim", decoder=decoder, decision=repaired, control=control)
            return
        if control == "infrastructure_failure":
            control = self.attempt("full pilot retry", lambda: self.pilot("full", decoder), attempts=1)
        if control == "pass":
            finished = self.attempt("full completion", lambda: self.train("full", decoder, 20))
            if isinstance(finished, str):
                control = finished
        self.status("complete" if control == "pass" else "review_control", decoder=decoder, control=control)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("original","code","output"):
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    os.umask(0o077)
    lane = Lane(args.original, args.code, args.output)
    lane.ops.mkdir(parents=True, exist_ok=True)
    with (lane.ops / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            lane.run()
        except Exception as exc:
            lane.status("interrupted", error=str(exc))
            raise
