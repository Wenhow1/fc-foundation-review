"""School admission for two registered design-Clean comparisons, with one lease per arm."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from fullwidth_school_guard import card_state, can_admit, now, proc_identity, read, try_lock, write

ROOT = Path(__file__).resolve().parent
OPS = ROOT / "ops"
DATA = ROOT.parents[1]
RUNTIME = DATA / "school_move_3132"
HEADS = ROOT.parent / "fullwidth-topk-seed11"
PREFERRED = ("pretrain-1L", "profile-mask-30")
BOOTSTRAP_MIB = 6144


def location(mode, arm):
    return ROOT / mode / "design-region-v1/design-clean" / (arm + "-b16-w0.1")


def report(directory, state, event=False, **fields):
    directory.mkdir(parents=True, exist_ok=True)
    item = dict(time=now(), state=state, **fields)
    write(directory / "status.json", item)
    if event:
        with (directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(item) + "\n")


def memory_gib():
    rows = Path("/proc/meminfo").read_text().splitlines()
    value = next(row for row in rows if row.startswith("MemAvailable:"))
    return int(value.split()[1]) / 2**20


def host_available():
    return memory_gib() >= 12 and os.getloadavg()[0] < len(os.sched_getaffinity(0))


def command(mode, arm, *extra):
    return ["bash", str(ROOT / "v2_run.sh"), mode, "--arm", arm, "--cohort", "design-clean",
            "--batch", "16", *extra]


def env(card=None, budget=0):
    return dict(os.environ, FC_V2_RUNTIME=str(RUNTIME), CUDA_VISIBLE_DEVICES="" if card is None else str(card),
                CUBLAS_WORKSPACE_CONFIG=":4096:8", V2_GPU_BUDGET_MIB=str(budget))


def verify_smoke(arm):
    import torch
    path = location("smoke", arm)
    rows = read(path / "metrics.json")
    assert len(rows) == 2 and [r["updates"] for r in rows] == [1, 2]
    assert all(math.isfinite(row["val_recon"]) and all(math.isfinite(k) for k in row["train"]) for row in rows)
    for name in ("best.pt", "last.pt", "epoch_001.pt", "epoch_002.pt"):
        ck = torch.load(path / name, weights_only=False, map_location="cpu", mmap=True)
        assert ck["history"] == rows[:ck["epoch"]] and ck["step"] == ck["epoch"]
        assert ck["best"] == min(row["val_recon"] for row in ck["history"])
        assert ck["config"]["arm"] == arm and ck["config"]["batch"] == 16
        if name == "best.pt":
            assert ck["history"][-1]["val_recon"] == min(row["val_recon"] for row in rows)
        elif name in ("last.pt", "epoch_002.pt"):
            assert ck["epoch"] == 2
        else:
            assert ck["epoch"] == 1


def smoke(arm):
    job = OPS / arm
    job.mkdir(parents=True, exist_ok=True)
    lock = try_lock(job / "smoke.lock")
    if lock is None:
        return
    with lock:
        marker = job / "smoke-ok.json"
        if marker.exists():
            return
        status = job / "smoke"
        try:
            while not host_available():
                report(status, "waiting_preprocessing_headroom", free_ram_gib=memory_gib())
                time.sleep(30)
            with (job / "smoke.log").open("a") as log:
                start = now()
                history = location("smoke", arm) / "metrics.json"
                complete = len(read(history)) if history.exists() else 0
                for end in range(complete + 1, 3):
                    report(status, "cpu_smoke", event=True, through=end)
                    subprocess.run(command("smoke", arm, "--through", str(end)), env=env(),
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                    assert len(read(location("smoke", arm) / "metrics.json")) == end
                verify_smoke(arm)
            write(marker, dict(arm=arm, start=start, verified=now(), epochs=2, cumulative_updates=[1, 2],
                               separate_processes=True, checkpoint_readback=["best", "last", "epoch_001", "epoch_002"]))
            report(status, "verified", event=True)
        except Exception as exc:
            report(status, "failed", event=True, error=repr(exc))
            write(job / "failed.json", dict(time=now(), stage="smoke", error=repr(exc)))
            raise


def validated_done(arm):
    marker = location("train", arm) / "done.json"
    if not marker.exists():
        return False
    data = read(marker)
    return (data["epoch"], data["updates"], data["config"]["arm"], data["config"]["split"]) == (
        20, 4660, arm, "26bea31f6d542abd45d69bc31c460e1602f94de9a58b1c8e075e666dcf9f6331")


def finished(arm):
    return validated_done(arm) or (OPS / arm / "failed.json").is_file()


def run_gpu(card, arm, mode, budget, leases):
    job = OPS / arm
    lane = OPS / ("gpu" + str(card))
    parent = os.getpid()
    def child_watchdog():
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != parent:
            os._exit(1)
    with (job / (mode + ".log")).open("a") as log:
        proc = subprocess.Popen(command(mode, arm), env=env(card, budget), stdout=log, stderr=subprocess.STDOUT,
                                pass_fds=tuple(fd.fileno() for fd in leases),
                                preexec_fn=child_watchdog)
        identity = proc_identity(proc.pid)
        assert identity["uid"] == os.getuid()
        report(job, "launched", True, arm=arm, mode=mode, gpu=card, child=identity, budget_mib=budget)
        high = 0
        hot = None
        reason = None
        try:
            while proc.poll() is None:
                sample = card_state(card, proc.pid)
                high = max(high, sample["child_used_mib"])
                if sample["temperature_c"] > 85:
                    hot = time.monotonic() if hot is None else hot
                else:
                    hot = None
                if not can_admit(sample, budget) or sample["child_used_mib"] > budget:
                    reason = "shared_gpu_budget"
                elif hot is not None and time.monotonic() - hot >= 300:
                    reason = "thermal_limit"
                elif memory_gib() < 8:
                    reason = "preprocessing_ram_priority"
                if reason and proc.poll() is None and proc_identity(proc.pid) == identity:
                    proc.terminate()
                    proc.wait()
                    break
                report(lane, mode, arm=arm, gpu=card, child=identity, budget_mib=budget,
                       peak_observed_mib=high, available_ram_gib=round(memory_gib(), 2), **sample)
                try:
                    proc.wait(timeout=.45 if mode == "measure" else 15)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None and proc_identity(proc.pid) == identity:
                proc.terminate()
                proc.wait()
        if reason:
            checkpoint = location("train", arm) / "metrics.json"
            last = len(read(checkpoint)) if checkpoint.exists() else 0
            report(job, "yielded", True, arm=arm, gpu=card, mode=mode, reason=reason,
                   completed_epoch=last, peak_observed_mib=high)
            return
        if proc.returncode:
            raise RuntimeError(f"{mode} exited {proc.returncode}: {job / (mode + '.log')}")
        if mode == "measure":
            peak = read(location(mode, arm) / "peak.json")
            assert peak["batch"] == 16 and peak["nodes"] == [416, 379]*16
            reserved = peak["peak_reserved"] / 2**20
            assert 0 < reserved <= budget - 1024
            measured = math.ceil(max(reserved * 1.25 + 1536, high + 384) / 128) * 128
            write(job / f"budget-gpu{card}.json", dict(time=now(), gpu=card, reserved_mib=reserved,
                  observed_mib=high, budget_mib=measured, nodes=peak["nodes"]))
            report(job, "measured", True, arm=arm, gpu=card, budget_mib=measured)
        else:
            assert validated_done(arm)
            report(job, "complete", True, arm=arm, gpu=card, updates=4660)


def lane_loop(card):
    lane = OPS / ("gpu" + str(card))
    lane.mkdir(parents=True, exist_ok=True)
    lane_lock = try_lock(lane / "supervisor.lock")
    if lane_lock is None:
        return
    primary = PREFERRED[card]
    with lane_lock:
        report(lane, "registered", True, primary=primary, guard=proc_identity(os.getpid()))
        while not all(finished(a) for a in PREFERRED):
            arm = primary if not finished(primary) else PREFERRED[1-card]
            job = OPS / arm
            job.mkdir(exist_ok=True)
            if not (job / "smoke-ok.json").is_file() or not host_available():
                report(lane, "waiting_smoke_or_cpu", arm=arm, available_ram_gib=round(memory_gib(), 2))
                time.sleep(15)
                continue
            budget_path = job / f"budget-gpu{card}.json"
            mode = "train" if budget_path.exists() else "measure"
            budget = read(budget_path)["budget_mib"] if budget_path.exists() else BOOTSTRAP_MIB
            sample = card_state(card)
            if sample["temperature_c"] >= 80 or not can_admit(sample, budget):
                report(lane, "waiting_for_card", arm=arm, mode=mode, required_mib=budget, **sample)
                time.sleep(15)
                continue
            card_lock = try_lock(HEADS / f"gpu{card}/guard.lock")
            if card_lock is None:
                report(lane, "existing_lane_active", arm=arm)
                time.sleep(15)
                continue
            with card_lock:
                unit_lock = try_lock(job / "train-and-measure.lock")
                if unit_lock is None:
                    report(lane, "other_lane_claimed_arm", arm=arm)
                else:
                    with unit_lock:
                        sample = card_state(card)
                        if (not finished(arm) and sample["temperature_c"] < 80 and can_admit(sample, budget)
                                and host_available()):
                            try:
                                run_gpu(card, arm, mode, budget, (card_lock, unit_lock, lane_lock))
                            except Exception as exc:
                                report(job, "failed", True, arm=arm, mode=mode, error=repr(exc))
                                write(job / "failed.json", dict(time=now(), stage=mode, error=repr(exc)))
            time.sleep(3)
        report(lane, "complete" if all(validated_done(a) for a in PREFERRED) else "failed_units", True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", choices=PREFERRED)
    group.add_argument("--gpu", type=int, choices=(0, 1))
    args = p.parse_args()
    os.umask(0o077)
    OPS.mkdir(exist_ok=True)
    subprocess.run(["sha256sum", "--strict", "--check", "numeric.sha256"], cwd=ROOT,
                   stdout=subprocess.DEVNULL, check=True)
    if args.smoke:
        smoke(args.smoke)
    else:
        lane_loop(args.gpu)
