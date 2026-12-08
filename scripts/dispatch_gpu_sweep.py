"""Memory-aware scheduling of independent OFAT jobs on two shared devices."""
import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil
from fcfoundation.training import atomic_json


def card_memory():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    return {i: (used, total) for i, used, total in (map(int, r.split(",")) for r in rows.splitlines())}


class Worker:
    def __init__(self, gpu, proc, child=None, log=None):
        self.gpu = gpu
        self.proc = proc
        self.child = child
        self.log = log

    def active(self):
        if self.child is not None:
            return self.child.poll() is None
        try:
            return self.proc.is_running() and self.proc.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def close(self):
        if self.log is not None:
            self.log.close()

    def stop(self):
        if self.active():
            self.proc.terminate()
            while self.active():
                time.sleep(0.1)
        self.close()


def existing_workers(script, root):
    found = {}
    # An in-flight worker can outlive its scheduler. Match owner, working directory,
    # script and output directory before adopting it.
    username = psutil.Process().username()
    for proc in psutil.process_iter(["username", "cmdline"]):
        argv = proc.info["cmdline"] or []
        if proc.info["username"] != username or str(script) not in argv or "--gpu" not in argv:
            continue
        if Path(proc.cwd()) != Path.cwd() or Path(argv[argv.index("--root")+1]).resolve() != root.resolve():
            continue
        key = (argv[argv.index("--factor")+1], json.loads(argv[argv.index("--value")+1]))
        if key in found:
            raise RuntimeError(f"duplicate live trial {key}")
        found[key] = Worker(int(argv[argv.index("--gpu")+1]), proc)
    return found


def main():
    p = argparse.ArgumentParser()
    for key in ("config", "cache", "root", "stage1"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--per-card", type=int, default=6)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    work = [("baseline",0)] + [(k,v) for k,levels in cfg["levels"].items() for v in levels if v != cfg["base"][k]]
    a.root.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().with_name("run_sweep_arm.py")
    running = existing_workers(script, a.root)
    def complete(task):
        return (a.root/f"{task[0]}_{task[1]}"/"complete.json").is_file()
    pending = deque(t for t in work if t not in running and not complete(t))
    previous = a.root/"queue.json"
    peaks = {0:0, 1:0}
    if previous.exists():
        peaks.update({int(k):v for k,v in json.loads(previous.read_text()).get("peak_card_used_MiB",{}).items()})
    while pending or running:
        for task,worker in list(running.items()):
            if not worker.active():
                worker.close()
                del running[task]
                if not complete(task):
                    raise RuntimeError(f"Trial {task} stopped before its result; see its log")
        cards = card_memory()
        for gpu,(used,total) in cards.items():
            peaks[gpu] = max(peaks[gpu], used)
            active = [t for t,w in running.items() if w.gpu == gpu]
            if used > .90*total and active:
                task = active[-1]
                running.pop(task).stop()
                pending.appendleft(task)
        # Conservative startup reservation includes allocator/context and allows for
        # competing users. Release only our own jobs if other processes grow.
        for gpu in (0,1):
            used,total = cards[gpu]
            active = [w for w in running.values() if w.gpu == gpu]
            host_free = psutil.virtual_memory().available
            if pending and len(active)<a.per_card and used+3000 < .9*total and host_free > 8*1024**3:
                task = pending.popleft()
                label = f"{task[0]}_{task[1]}"
                log = (a.root/f"{label}.log").open("a")
                cmd = [sys.executable,"-u",str(script),"--gpu",str(gpu),"--factor",task[0],"--value",str(task[1])]
                for k in ("cache","config","root","stage1"):
                    cmd.extend(["--"+k,str(getattr(a,k))])
                child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                running[task] = Worker(gpu, psutil.Process(child.pid), child, log)
        atomic_json(a.root/"queue.json", {
            "running": {f"{k}_{v}":w.gpu for (k,v),w in running.items()}, "pending":list(pending),
            "completed":[f"{k}_{v}" for k,v in work if complete((k,v))],
            "peak_card_used_MiB":peaks, "card_total_MiB":{g:s[1] for g,s in cards.items()},
            "per_card_limit":a.per_card,
        })
        if pending or running:
            time.sleep(4)


if __name__ == "__main__":
    main()
