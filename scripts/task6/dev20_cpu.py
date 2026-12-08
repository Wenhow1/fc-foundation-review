"""Run the three independent development-only CPU readouts on the original full checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


TASKS = ("ucla", "adhd", "asd")
ROOT = Path(__file__).resolve().parent


def write_state(path, **values):
    payload = {"updated_utc": datetime.now(timezone.utc).isoformat(), **values}
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def run_lane(job, task):
    status = job / "ops" / (task + ".json")
    output = job / "ops" / (task + ".log")
    dataset = ["--job", str(job), "--task", task]
    keys = job / "ops" / (task + "-smoke-keys.private.json")
    stages = [
        ("select_smoke", "dev20_h1.py", ["--smoke-keys", str(keys)]),
        ("extract_smoke", "dev20_features.py", ["--keys", str(keys)]),
        ("fit_smoke", "dev20_h1.py", ["--smoke"]),
        ("extract_full_cohort", "dev20_features.py", []),
        ("fit_full_cohort", "dev20_h1.py", []),
    ]
    with output.open("a", buffering=1) as log:
        for stage, entry, args in stages:
            write_state(status, task=task, stage=stage, state="running", log=str(output))
            print(datetime.now(timezone.utc).isoformat(), stage, file=log)
            call = [sys.executable, "-u", str(ROOT / entry), *dataset, *args]
            try:
                subprocess.run(call, check=True, stdout=log, stderr=subprocess.STDOUT)
            except Exception as exc:
                write_state(status, task=task, stage=stage, state="failed", error=str(exc), log=str(output))
                return False
        write_state(status, task=task, state="complete", results="results/" + task)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    job = args.job.resolve()
    os.umask(0o077)
    (job / "ops").mkdir(parents=True, exist_ok=True)
    with (job / "ops/dispatcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                          OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                          OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
        # The extraction imports the original training code and its registered data environment.
        base = job.parent.parent
        source = base / "runs/task6"
        arch = base / "runs/arch25"
        data = Path(os.environ["FC_DATA_ROOT"])
        stack = [source, source / "deps-2216", arch / "code", base / "runs/nov24_grid/code",
                 *(base / "ops" / name for name in ("task29", "task22", "task21")),
                 base / "ops/task27/repo/scripts/infra27", base / "ops/task27/repo/src/fcfoundation"]
        os.environ["PYTHONPATH"] = os.pathsep.join([*(str(p) for p in stack), os.environ.get("PYTHONPATH", "")])
        os.environ["FC_SCALE_RUN"] = str(base / "runs/task21")
        os.environ["FC_CONFIRM_RUN"] = str(base / "runs/task22")
        os.chdir(data / "task18_preflight_673aac7")
        status = job / "ops/status.json"
        write_state(status, state="checking_manifest", tasks=TASKS, threads_per_task=args.threads)
        try:
            subprocess.run([sys.executable, "-u", str(ROOT / "dev20_manifest.py"), "--job", str(job)], check=True)
            write_state(status, state="running", tasks=TASKS, threads_per_task=args.threads)
            with ThreadPoolExecutor(max_workers=len(TASKS)) as pool:
                outcome = dict(zip(TASKS, pool.map(lambda task: run_lane(job, task), TASKS)))
            write_state(status, state="complete" if all(outcome.values()) else "check_failed_task",
                        completed=outcome, threads_per_task=args.threads)
            return 0 if all(outcome.values()) else 1
        except Exception as exc:
            write_state(status, state="failed", error=str(exc))
            raise


if __name__ == "__main__":
    sys.exit(main())
