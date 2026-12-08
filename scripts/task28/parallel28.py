"""Resource-gated school CPU workers, one publisher, and atomic participant receipts."""
import json
import multiprocessing
import os
import signal
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from prepare import PRIVATE
from queue28 import DATASETS, SUMMARY, atomic, publish, receipt_path, run_one

LONG_BATCH = os.environ.get("FC_TASK28_LONG42") == "1"
PER_PERSON = 8 if LONG_BATCH else 4
SLOTS = 24 // PER_PERSON
INTERVAL = 10


def cpu_swap():
    cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    stat = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return sum(cpu), cpu[3], int(stat["pswpout"]), time.monotonic()


def resources(previous, now):
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    def pressure(kind, field):
        line = Path(f"/proc/pressure/{kind}").read_text().splitlines()[1]
        return float(dict(s.split("=") for s in line.split()[1:])[field])
    return dict(available_gib=int(mem["MemAvailable"].split()[0])/1024**2,
                idle_pct=100*(now[1]-previous[1])/max(1,now[0]-previous[0]),
                swap_out_mib_s=(now[2]-previous[2])*os.sysconf("SC_PAGE_SIZE")/2**20 /
                               max(.01,now[3]-previous[3]),
                mem_full_10=pressure("memory","avg10"), mem_full_60=pressure("memory","avg60"),
                io_full_10=pressure("io","avg10"), load1=os.getloadavg()[0],
                disk_free_gib=shutil.disk_usage(PRIVATE).free/2**30)


def room(r, workers_after_start, remaining_reservations):
    if r["load1"] >= .75 * os.cpu_count() or r["disk_free_gib"] < 48 * workers_after_start:
        return False
    if workers_after_start == 1:
        return r["available_gib"] >= max(14, 8 + remaining_reservations) and r["idle_pct"] >= 25
    return (r["available_gib"] >= 8 + remaining_reservations and r["idle_pct"] >= 45 and
            r["mem_full_10"] < 2 and r["mem_full_60"] < 1.5 and r["io_full_10"] < 3 and
            r["swap_out_mib_s"] < 1)


def memory_budget(row, large_retry):
    # Sites represented by the measured short-scan pair use bounded 6 GiB jobs.
    # Any killed small job returns with a larger budget before being counted.
    if LONG_BATCH:
        return 20 if large_retry else 18
    if not large_retry and (row["dataset"] == "SRPBS-SZ" or row["site"] == "EMC_1"):
        return 6
    return 12


def unspent(job):
    # Only credit charged anonymous memory, not file cache or duplicated RSS.
    path = receipt_path(job["row"]).parent / "worker_scope.private.json"
    try:
        scope = json.loads(path.read_text())
        if scope["unit_pid"] != job["process"].pid:
            return job["budget"]
        group = Path("/sys/fs/cgroup") / scope["path"].lstrip("/")
        anon = dict(x.split() for x in (group/"memory.stat").read_text().splitlines())["anon"]
        return max(0., job["budget"]-int(anon)/2**30)
    except (OSError, KeyError, ValueError):
        return job["budget"]


def tree_rss_mib(pid):
    # Summed RSS can count shared pages twice. Include descendants across PID namespaces.
    seen, todo, kb = set(), [pid], 0
    while todo:
        current = todo.pop()
        if current in seen:
            continue
        seen.add(current)
        proc = Path("/proc") / str(current)
        try:
            for line in (proc / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    kb += int(line.split()[1])
                    break
            for task in (proc / "task").iterdir():
                try:
                    todo.extend(map(int,(task/"children").read_text().split()))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    pass
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return kb/1024


def scoped_worker(budget, unit_pid):
    row = json.load(sys.stdin)
    if LONG_BATCH:
        from onrc_batch import configure_worker
        configure_worker(row)
    relative = Path("/proc/self/cgroup").read_text().strip().split("::",1)[1]
    group = Path("/sys/fs/cgroup") / relative.lstrip("/")
    if (group.name != f"task28w{unit_pid}.scope" or
        (group/"memory.max").read_text().strip() != str(budget*2**30) or
        (group/"memory.swap.max").read_text().strip() != "0"):
        raise RuntimeError("task memory scope was not applied")
    w = receipt_path(row).parent
    w.mkdir(parents=True, exist_ok=True)
    atomic(w/"worker_scope.private.json", json.dumps(dict(unit_pid=unit_pid,path=relative)))
    def memory_check():
        events = dict(x.split() for x in (group/"memory.events").read_text().splitlines())
        if int(events["oom_kill"]):
            raise MemoryError("worker memory cap reached; retry with larger reservation")
    run_one(row, wait_for_resources=False, before_commit=memory_check)


def worker(row, cpus, budget, scope_available):
    os.setsid()
    os.sched_setaffinity(0, cpus)
    os.nice(max(0, 19-os.getpriority(os.PRIO_PROCESS, 0)))
    if not scope_available:
        run_one(row, wait_for_resources=False)
        return
    pid = os.getpid()
    args = ["systemd-run","--user","--scope","--quiet","--no-ask-password",f"--unit=task28w{pid}",
            f"--property=MemoryHigh={budget*1024-512}M", f"--property=MemoryMax={budget}G",
            "--property=MemorySwapMax=0",*(["timeout","4h"] if LONG_BATCH else []),sys.executable,str(Path(__file__).resolve()),str(budget),str(pid)]
    result = subprocess.run(args,input=json.dumps(row),text=True)
    if result.returncode:
        raise SystemExit(result.returncode)


def defer_extra(job):
    """Requeue an unfinished extra participant if host memory is under acute pressure."""
    proc = job["process"]
    row = job["row"]
    receipt = receipt_path(row)
    if receipt.exists() or not proc.is_alive():
        return False
    try:
        if os.getpgid(proc.pid) != proc.pid:
            return False
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    proc.join(timeout=5)
    if proc.is_alive():
        os.killpg(proc.pid, signal.SIGKILL)
        proc.join()
    if receipt.exists():
        return False
    preserve_partial(receipt)
    return True


def preserve_partial(receipt):
    work = receipt.parent
    # Keep partial intermediates for inspection; never ingest an interrupted
    # C-PAC output tree as a newly finished preprocessing result.
    out = work / "out"
    if out.is_dir() and not (work / "preprocessed.ok").exists():
        out.rename(work / f"out.deferred.{time.time_ns()}")


def parallel_batch(records, pilots, stats, cpus, publish_result=publish):
    if len(cpus) < PER_PERSON*SLOTS:
        raise ValueError("parallel launcher must provide 24 distinct CPU IDs")
    cpus = sorted(cpus)[:PER_PERSON*SLOTS]
    os.sched_setaffinity(0, cpus[:PER_PERSON])
    # Only the parent publishes. Every fork also retains the global queue lock
    # until its participant exits, including if the controller is interrupted.
    ctx = multiprocessing.get_context("fork")
    queues = [deque(row for row in records if row["dataset"] == ds and
                    not receipt_path(row).exists()) for ds in DATASETS if stats[ds]["batch_ready"]]
    pending = deque()
    while any(queues):
        for queue in queues:
            if queue:
                pending.append(queue.popleft())
    jobs = {}
    started = time.time()
    completed = []
    retry = set()
    paired_samples = 0
    paired_idle_total = 0.0
    paired_available_min = None
    paired_swap_max = 0.0
    scope_available = subprocess.run(["systemctl","--user","show-environment"],
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode == 0
    previous = cpu_swap()
    healthy = 0
    next_start = 0.
    no_extra_until = 0.
    acute_ticks = 0
    deferred = 0
    overlap_seconds = 0.
    minimum_available = float("inf")
    max_swap_out = 0.
    max_workers = 0
    while pending or jobs:
        time.sleep(INTERVAL)
        now = cpu_swap()
        r = resources(previous, now)
        dt = now[3] - previous[3]
        previous = now
        if len(jobs) >= 2 and all(j["process"].is_alive() for j in jobs.values()):
            overlap_seconds += dt
            paired_samples += 1
            paired_idle_total += r["idle_pct"]
            paired_available_min = min(r["available_gib"], paired_available_min
                                       if paired_available_min is not None else r["available_gib"])
            paired_swap_max = max(paired_swap_max, r["swap_out_mib_s"])
        minimum_available = min(minimum_available,r["available_gib"])
        max_swap_out = max(max_swap_out,r["swap_out_mib_s"])
        acute = (r["available_gib"] < 8 or
                 (r["mem_full_10"] > 5 and (r["swap_out_mib_s"] > 1 or r["available_gib"] < 12)))
        acute_ticks = acute_ticks + 1 if acute else 0
        if len(jobs) >= 2 and acute_ticks >= 3:
            newest = max(jobs, key=lambda slot: jobs[slot]["start"])
            if defer_extra(jobs[newest]):
                pending.appendleft(jobs.pop(newest)["row"])
                deferred += 1
                no_extra_until = now[3] + 600
        # Require consecutive low-pressure samples. Apply actual memory reservations
        # again immediately before every admission.
        healthy = healthy+1 if room(r, 2, 0) else 0
        for slot, job in list(jobs.items()):
            proc, row = job["process"],job["row"]
            if proc.is_alive():
                job["peak"] = max(job["peak"], tree_rss_mib(proc.pid))
                continue
            proc.join()
            path = receipt_path(row)
            if not path.is_file():
                preserve_partial(path)
                if job["scoped"]:
                    stamp = path.parent / "worker_scope.private.json"
                    registered = stamp.exists() and json.loads(stamp.read_text())["unit_pid"] == proc.pid
                    if not registered:
                        # If the user service manager is unavailable after logout,
                        # the detached controller can still finish in single-worker mode.
                        scope_available = False
                        pending.appendleft(row)
                        del jobs[slot]
                        continue
                if str(path) not in retry:
                    retry.add(str(path))
                    pending.append(row)
                else:
                    atomic(path, json.dumps(dict(admitted=[], error="worker_exit_without_receipt",
                                                 exit_code=proc.exitcode, seconds=now[3]-job["start"])))
            if path.is_file():
                result = json.loads(path.read_text())
                completed.append(dict(dataset=row["dataset"], seconds=result["seconds"],
                                      admitted=len(result["admitted"]), peak_rss_mib=job["peak"]))
                publish_result(records, pilots)
            del jobs[slot]
        if LONG_BATCH and not scope_available:
            scope_available = subprocess.run(["systemctl","--user","show-environment"],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode == 0
            if not scope_available:
                continue
        for slot in range(SLOTS if scope_available else 1):
            if not pending or slot in jobs or time.monotonic() < next_start or (not scope_available and jobs):
                continue
            budget = memory_budget(pending[0], str(receipt_path(pending[0])) in retry)
            remaining = budget + sum(unspent(j) for j in jobs.values())
            if not room(r, len(jobs)+1, remaining) or (jobs and (healthy < 3 or now[3] < no_extra_until)):
                continue
            row = pending.popleft()
            block = cpus[PER_PERSON*slot:PER_PERSON*(slot+1)]
            proc = ctx.Process(target=worker,args=(row,block,budget,scope_available))
            proc.start()
            jobs[slot] = dict(process=proc,row=row,peak=0,start=time.monotonic(),budget=budget,scoped=scope_available)
            next_start = time.monotonic()+(120 if len(jobs)>=2 else 45)
            break
        max_workers = max(max_workers, len(jobs))
        state = dict(started_unix=started, updated_unix=time.time(), core_ids=cpus,
                     limits=dict(workers=SLOTS, per_person_cpus=PER_PERSON), resources=r,
                     active=[dict(slot=s,dataset=j["row"]["dataset"],pid=j["process"].pid,
                                  peak_rss_mib=j["peak"],budget_gib=j["budget"],
                                  unspent_gib=unspent(j)) for s,j in jobs.items()],
                     deferred_for_pressure=deferred, overlap_seconds=overlap_seconds,
                     paired_samples=paired_samples, paired_min_available_gib=paired_available_min,
                     paired_mean_idle_pct=paired_idle_total/paired_samples if paired_samples else None,
                     paired_max_swap_out_mib_s=paired_swap_max,
                     max_workers=max_workers, minimum_available_gib=minimum_available,
                     max_swap_out_mib_s=max_swap_out, queued=len(pending), completed=len(completed),
                     successful=sum(bool(c["admitted"]) for c in completed),
                     max_sampled_worker_rss_mib=max([0]+[c["peak_rss_mib"] for c in completed]
                                                    +[j["peak"] for j in jobs.values()]))
        atomic(PRIVATE / "parallel_state.json",json.dumps(state)+"\n")
        if not jobs or completed:
            atomic(SUMMARY / "parallel_rate.json", json.dumps(
                {k:state[k] for k in ("started_unix","updated_unix","completed","successful",
                                      "max_sampled_worker_rss_mib")})+"\n")


if __name__ == "__main__":
    scoped_worker(int(sys.argv[1]), int(sys.argv[2]))
