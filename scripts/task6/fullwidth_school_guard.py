"""Run the assigned full-width Top-K heads on the two shared school GPUs."""
import argparse
import ctypes
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
AGGREGATIONS = ("pool", "flatten")
# Total process budget for the first largest-K CUDA step, including context.
MEASURE_MIB = 4096
CONTEXT_MIB = 1024


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def query(*fields):
    output = subprocess.check_output(["nvidia-smi", *fields, "--format=csv,noheader,nounits"],
                                     text=True, timeout=15)
    return [line.split(", ") for line in output.splitlines() if line.strip()]


def card_state(card, child=None):
    uuid, free, temperature = query("-i", str(card), "--query-gpu=uuid,memory.free,temperature.gpu")[0]
    own = current = 0
    other = False
    unknown_own = []
    for proc_uuid, pid, used in query("--query-compute-apps=gpu_uuid,pid,used_memory"):
        if proc_uuid != uuid:
            continue
        proc = Path("/proc") / pid
        try:
            uid = proc.stat().st_uid
        except FileNotFoundError:
            continue
        if uid != os.getuid():
            other = True
        elif int(pid) == child:
            current += int(used)
        else:
            own += int(used)
            # Other jobs of this account have no registered peak in this queue.
            unknown_own.append(int(pid))
    available = int(free) + current - (1024 if other else 8192)
    if other:
        available = min(available, 10240 - own)
    return dict(temperature_c=int(temperature), free_mib=int(free), other_user_compute=other,
                own_additional_pids=unknown_own, child_used_mib=current, available_mib=available)


def can_admit(state, budget):
    return not state["own_additional_pids"] and state["available_mib"] >= budget


def proc_identity(pid):
    path = Path("/proc") / str(pid)
    return {"pid": pid, "uid": path.stat().st_uid,
            "start_ticks": int((path / "stat").read_text().rsplit(")", 1)[1].split()[19])}


def try_lock(path):
    lock = path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock
    except BlockingIOError:
        lock.close()
        return None


def verified_train(unit):
    marker = unit / "train/done.json"
    if not marker.exists():
        return False
    data = read(marker)
    expected = data["aggregate_sha256"]
    actual = hashlib.sha256((unit / "train/aggregate.csv").read_bytes()).hexdigest()
    if (actual != expected or data["task"] != unit.parent.name
            or data["aggregation"] != unit.name or data["mode"] != "train"):
        raise ValueError(f"Training receipt differs: {unit}")
    return True


def relay_ucla(source):
    task = ROOT / "ucla"
    task.mkdir(parents=True, exist_ok=True)
    assignment = task / "card-assignment.json"
    state_file = task / "relay-status.json"
    guard_id = proc_identity(os.getpid())
    def state(phase, **fields):
        write(state_file, dict(time=now(), state=phase, guard=guard_id, task="ucla",
                               encoder_seed=11, **fields))
    shared = try_lock(task / "allocation.lock")
    if shared is None:
        return
    with shared:
        try:
            while True:
                pending = [method for method in AGGREGATIONS if not verified_train(task / method)]
                if not pending:
                    state("complete")
                    return
                # A prior measurement or train checkpoint on GPU0, or an existing
                # assignment, keeps the originally chosen physical device.
                assigned = None
                if assignment.exists():
                    ticket = read(assignment)
                    if (ticket["task"], ticket["encoder_seed"], ticket["source"]) != ("ucla", 11, str(source)):
                        raise ValueError("UCLA allocation ticket differs from the frozen job")
                    assigned = ticket["card"]
                    if assigned not in (0, 1):
                        raise ValueError("Invalid GPU on UCLA allocation ticket")
                measured = task / pending[0] / "measure/school-budget.json"
                required = read(measured)["budget_mib"] if measured.exists() else MEASURE_MIB
                if assigned is None and any((task / m / stage / "protocol.json").exists()
                                            for m in AGGREGATIONS for stage in ("measure", "train")):
                    assigned = 0
                adhd_complete = all(verified_train(ROOT / "adhd" / m) for m in AGGREGATIONS)
                candidates = [assigned] if assigned is not None else ([0, 1] if adhd_complete else [0])
                sampled = {}
                for card in candidates:
                    lane = ROOT / f"gpu{card}"
                    lane.mkdir(exist_ok=True)
                    lock = try_lock(lane / "guard.lock")
                    if lock is None:
                        sampled[str(card)] = dict(physical_lane_locked=True)
                        continue
                    with lock:
                        status = sampled[str(card)] = card_state(card)
                        if status["temperature_c"] >= 80 or not can_admit(status, required):
                            continue
                        ticket = dict(time=now(), task="ucla", encoder_seed=11, card=card,
                                      adhd_both_verified=adhd_complete, decision_samples=sampled,
                                      source=str(source), pending=pending)
                        if not assignment.exists():
                            write(assignment, ticket)
                        state("assigned", card=card, physical_state=str(lane / "status.json"))
                        if card == 1:
                            write(ROOT / "gpu0/status.json", dict(time=now(), task="ucla",
                                  state="assigned_to_gpu1", guard=guard_id, ticket=str(assignment)))
                        guard(card, source, "ucla", lock)
                        outcome = read(lane / "status.json")
                        state(outcome["state"], card=card, physical_state=str(lane / "status.json"))
                        return
                state("waiting_for_card", pending=pending, fixed_card=assigned,
                      adhd_both_verified=adhd_complete, samples=sampled)
                time.sleep(15)
        except BaseException as exc:
            state("failed", error=repr(exc))
            raise


def guard(card, source, task, lock):
    lane = ROOT / f"gpu{card}"
    identity = proc_identity(os.getpid())
    def status(state, **fields):
        data = dict(time=now(), state=state, gpu=card, task=task, encoder_seed=11,
                    guard=identity, **fields)
        write(lane / "status.json", data)
        return data

    def event(state, **fields):
        data = status(state, **fields)
        with (lane / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(data) + "\n")

    base_env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                    PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    def child_watchdog():
        # A killed guard must not leave an unmonitored GPU trainer behind.
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != identity["pid"]:
            os._exit(1)

    def command(method, mode, device):
        path = ROOT / task / method / mode
        path.mkdir(exist_ok=True, parents=True)
        return [sys.executable, "-Bu", str(ROOT / "fullwidth_topk.py"),
                "--source", str(source), "--output", str(path), "--task", task,
                "--aggregation", method, "--mode", mode, "--device", device]

    def process_gpu(method, mode, budget, log):
        dest = ROOT / task / method / mode
        cmd = command(method, mode, "cuda")
        flag = dest / "yield.flag"
        flag.unlink(missing_ok=True)
        start = card_state(card)
        if start["temperature_c"] >= 80 or not can_admit(start, budget):
            return False
        proc = subprocess.Popen(cmd + ["--cap-mib", str(budget - CONTEXT_MIB),
                                      "--yield-file", str(flag)],
                                stdout=log, stderr=subprocess.STDOUT,
                                env=dict(base_env, CUDA_VISIBLE_DEVICES=str(card)),
                                preexec_fn=child_watchdog, pass_fds=(lock.fileno(),))
        child = proc_identity(proc.pid)
        if child["uid"] != identity["uid"]:
            raise RuntimeError("Trainer uid differs from the guard")
        event("launched", aggregation=method, mode=mode, child=child, budget_mib=budget,
              admission=start)
        high = 0
        hot_since = None
        try:
            while proc.poll() is None:
                sampled = card_state(card, proc.pid)
                high = max(high, sampled["child_used_mib"])
                if sampled["temperature_c"] > 85:
                    if hot_since is None:
                        hot_since = time.monotonic()
                else:
                    hot_since = None
                overheat = hot_since is not None and time.monotonic() - hot_since >= 300
                if overheat or not can_admit(sampled, budget) or sampled["child_used_mib"] > budget:
                    if not flag.exists() and proc.poll() is None and proc_identity(proc.pid) == child:
                        flag.touch()
                        event("yield_requested", aggregation=method, mode=mode, child=child,
                              thermal_limit=overheat, sample=sampled, budget_mib=budget)
                status("yield_at_checkpoint" if flag.exists() else mode, aggregation=method,
                       child=child, budget_mib=budget, peak_observed_mib=high, **sampled)
                try:
                    proc.wait(timeout=0.4 if mode == "measure" else 15)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None and proc_identity(proc.pid) == child:
                proc.terminate()
                proc.wait()
        event("child_exit", aggregation=method, mode=mode, returncode=proc.returncode,
              peak_observed_mib=high, budget_mib=budget)
        if proc.returncode == 75:
            time.sleep(30)
            return False
        if proc.returncode:
            raise RuntimeError(f"{method}/{mode} exited {proc.returncode}, see worker.log")
        if not (dest / "done.json").is_file():
            raise RuntimeError(f"{method}/{mode} omitted completion receipt")
        if mode == "measure":
            measurement = read(dest / "peak.json")
            reservation = measurement["reserved_mib"]
            if (not 0 < measurement["allocated_mib"] <= reservation <= budget - CONTEXT_MIB
                    or measurement["k"] != 32 or measurement["batch_size"] != 32):
                raise RuntimeError("Invalid maximum-K/full-batch GPU measurement")
            total = max(reservation * 1.25 + CONTEXT_MIB, high + 256, CONTEXT_MIB + 512)
            write(dest / "school-budget.json",
                  dict(time=now(), reserved_mib=reservation, observed_mib=high,
                       budget_mib=math.ceil(total / 128) * 128))
        return True

    def check_cpu(method):
        dest = ROOT / task / method / "smoke"
        cmd = command(method, "smoke", "cpu")
        if not (dest / "done.json").exists():
            event("cpu_checkpoint_smoke", aggregation=method)
            with (dest / "worker.log").open("a") as log:
                subprocess.run(cmd, env=dict(base_env, CUDA_VISIBLE_DEVICES=""),
                               stdout=log, stderr=subprocess.STDOUT, check=True,
                               preexec_fn=child_watchdog, pass_fds=(lock.fileno(),))
        receipt = read(dest / "done.json")
        if receipt["mode"] != "smoke" or receipt["epochs"] != 2 or receipt["resumed"] is not True:
            raise RuntimeError(f"Invalid two-epoch CPU resume receipt: {method}")
        event("cpu_checkpoint_verified", aggregation=method)

    def run_unit(method):
        unit = ROOT / task / method
        while not (unit / "train/done.json").exists():
            peak = unit / "measure/school-budget.json"
            mode = "train" if peak.is_file() else "measure"
            budget = read(peak)["budget_mib"] if peak.is_file() else MEASURE_MIB
            sampled = card_state(card)
            if sampled["temperature_c"] >= 80 or not can_admit(sampled, budget):
                status("waiting_for_card", aggregation=method, mode=mode,
                       required_mib=budget, **sampled)
                time.sleep(30)
                continue
            dest = unit / mode
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / "worker.log").open("a") as log:
                process_gpu(method, mode, budget, log)
        if not (unit / "train/aggregate.csv").is_file():
            raise RuntimeError("Completed train receipt lacks aggregate.csv")
        event("unit_completed", aggregation=method)

    try:
        subprocess.run(["sha256sum", "--check", "--strict", "release.sha256"],
                       cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
        event("guard_started", free_disk_bytes=shutil.disk_usage(ROOT).free)
        failures = {}
        for run_stage in (check_cpu, run_unit):
            for method in AGGREGATIONS:
                if method in failures:
                    continue
                try:
                    run_stage(method)
                except Exception as exc:
                    failures[method] = dict(stage=run_stage.__name__, error=repr(exc))
                    event("unit_failed", aggregation=method, **failures[method])
        event("failed_units" if failures else "complete", failed=failures)
    except BaseException as exc:
        event("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=int, choices=(0, 1))
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    source = args.source.resolve(strict=True)
    if args.card == 0:
        relay_ucla(source)
    else:
        lane = ROOT / f"gpu{args.card}"
        lane.mkdir(exist_ok=True)
        lock = try_lock(lane / "guard.lock")
        if lock is not None:
            with lock:
                guard(args.card, source, "adhd", lock)
