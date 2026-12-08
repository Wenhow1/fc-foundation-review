"""Join independent A and B processes, safely retry from private checkpoints, then run paired probes."""

import fcntl, json, os, subprocess, time
from pathlib import Path

R = Path.cwd()


def read(p):
    return json.loads((R / p).read_text())


def status(phase, **values):
    dest = R / "status.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(dict(phase=phase, updated=time.time(), **values), indent=2)
    )
    tmp.replace(dest)


def live(pid):
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().split(") ")[1][0] != "Z"
    except FileNotFoundError:
        return False


def start(script, log):
    with (R / "logs" / log).open("a") as f:
        return subprocess.Popen(["bash", "ops/run36.sh", script], stdout=f, stderr=f)


def main():
    os.umask(0o077)
    lock = (R / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = {
        "A": ("a.pid", "a_done.json", "alignment", "a.log"),
        "B": ("b_extract.pid", "b_extract_status.json", "region_mean", "b_extract.log"),
    }
    pids = {k: int((R / v[0]).read_text()) for k, v in jobs.items()}
    tried = set()
    failed = {}
    owned = {}
    while True:
        finished = []
        for k, (pidfile, marker, script, log) in jobs.items():
            if (R / marker).exists() and (
                k == "A" or read(marker)["phase"] == "complete"
            ):
                finished.append(k)
                continue
            if k in owned:
                owned[k].poll()
            if live(pids[k]):
                continue
            if k in tried:
                failed[k] = log
                continue
            tried.add(k)
            owned[k] = start(script, log)
            pids[k] = owned[k].pid
            (R / pidfile).write_text(str(pids[k]))
        if len(finished) + len(failed) == len(jobs):
            break
        status("parallel_cpu", complete=finished, errors=failed, pids=pids)
        time.sleep(20)
    if failed:
        status("failed", log=failed)
        return
    status("roi_probes")
    p = start("probes", "probes.log")
    if p.wait() != 0:
        status("failed", log="logs/probes.log")
        return
    assert read("b_probe_status.json")["phase"] == "complete"
    status("complete")


if __name__ == "__main__":
    main()
