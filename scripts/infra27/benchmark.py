"""One C0 short test on the AutoDL 5090. A CPU-only parent enforces the time and occupancy limits."""

import argparse
import json
import math
import multiprocessing
import os
import subprocess
import time
from pathlib import Path


def gpu_info():
    def query(fields):
        return subprocess.check_output(
            ["nvidia-smi", fields, "--format=csv,noheader,nounits"], text=True, timeout=3
        ).strip()

    name, free = query("--query-gpu=name,memory.free").split(",")
    pids = {int(line) for line in query("--query-compute-apps=pid").splitlines()}
    return name, int(free), pids


def priority_busy():
    runs = Path(os.environ["FC_SCALE_RUN"]).parent
    for name in ("task22", "task23", "task23_fine"):
        state = json.loads((runs / name / "aggregate/queue.json").read_text())
        if state["active"] or state["pending"] or (name == "task22" and state["stage"] == "probes"):
            return True
    return False


def measure(batch_size, cap):
    import torch
    from run import batches, make, signed_rows, train_step, worker

    args = argparse.Namespace(
        arm="C0",
        seed=11,
        qk_norm=False,
        pre_ln=False,
        cosine=False,
        batch_people=batch_size,
        pack_nodes=cap,
    )
    rows, _ = signed_rows()
    worker.configure_gpu()
    torch.cuda.set_per_process_memory_fraction(
        16 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    model, opt, peak = make(args, "cuda")
    model.train()
    seen = set()
    warm_people, timed_people = 8, 64
    per_epoch = math.ceil(len(rows) / batch_size)
    groups = batches(rows, 1, batch_size, seen, limit=warm_people + timed_people)
    timed_views = 0
    for i in range(1, (warm_people + timed_people) // batch_size + 1):
        if i == warm_people // batch_size + 1:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
        group = next(groups)
        result = train_step(model, opt, group, 1, i, peak, 10 * per_epoch, args)
        if result["event"]:
            raise RuntimeError(result["event"])
        if i > warm_people // batch_size:
            timed_views += sum(len(items) for _, items in group)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    print(
        json.dumps(
            {
                "batch_people": batch_size,
                "pack_nodes": cap,
                "timed_people": timed_people,
                "timed_views": timed_views,
                "timed_updates": timed_people // batch_size,
                "seconds": elapsed,
                "epoch_updates": per_epoch,
                "projected_train_minutes": elapsed * len(rows) / timed_people / 60,
                "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-people", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--pack-nodes", type=int, default=600)
    args = parser.parse_args()
    if args.pack_nodes <= 0:
        parser.error("pack-nodes must be positive")
    start = time.monotonic()
    name, free, pids = gpu_info()
    if "5090" not in name or pids or free < 18 * 1024 or priority_busy():
        raise SystemExit("Skipped: priority work active or insufficient exclusive 5090 capacity.")
    job = multiprocessing.get_context("spawn").Process(
        target=measure, args=(args.batch_people, args.pack_nodes)
    )
    job.start()
    try:
        while job.is_alive():
            if time.monotonic() - start >= 540:
                raise SystemExit("Stopped: short-test time limit.")
            _, _, active = gpu_info()
            if active - {job.pid} or priority_busy():
                raise SystemExit("Stopped: released capacity to other work.")
            job.join(1)
        if job.exitcode:
            raise SystemExit(job.exitcode)
    finally:
        if job.is_alive():
            job.kill()
            job.join()


if __name__ == "__main__":
    main()
