"""Run both ASD full-width heads on the AutoDL GPU, with measured admission and resume."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


SOURCE = Path('/root/autodl-tmp/fc/runs/task6-dev20-full')
JOB = Path('/root/autodl-tmp/fc/runs/task6-fullwidth-topk-autodl-20261202')
OPS = JOB / 'ops'
CODE = JOB / 'code'
HEAD_PROCESS_BUDGET_MIB = 6144
ALLOCATOR_LIMIT_MIB = 4608
GPU_HEADROOM_MIB = 2048


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as tmp:
        json.dump(obj, tmp, sort_keys=True, allow_nan=False)
        tmp.write('\n')
    os.replace(tmp.name, path)


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def audit(event, **fields):
    with (OPS / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(timestamp=stamp(), event=event, **fields), sort_keys=True) + '\n')


def state(phase, **fields):
    save(OPS / 'status.json', dict(timestamp=stamp(), phase=phase, supervisor_pid=os.getpid(), **fields))


def gpu():
    def smi(query):
        raw = subprocess.check_output(['nvidia-smi', '-i', '0', query, '--format=csv,noheader,nounits'], text=True, timeout=10)
        return [line.split(', ') for line in raw.strip().splitlines() if line.strip()]

    free, used, util = map(int, smi('--query-gpu=memory.free,memory.used,utilization.gpu')[0])
    processes = {int(pid): int(used) for pid, used in smi('--query-compute-apps=pid,used_gpu_memory') if pid.isdigit() and used.isdigit()}
    return dict(free_mib=free, used_mib=used, utilization_pct=util, processes=processes)


def check_release():
    release = read(OPS / 'release.json')
    for name in ('dev20_h1.py', 'fullwidth_topk.py'):
        observed = hashlib.sha256((CODE / name).read_bytes()).hexdigest()
        if observed != release[name]:
            raise ValueError('Released code digest differs for ' + name)
    if release['dev20_h1.py'] != read(OPS / 'source-integrity.json')['h1_sha256']:
        raise ValueError('Frozen original source helper differs')
    return release


def check_done(out, mode):
    done = read(out / 'done.json')
    protocol = read(out / 'protocol.json')
    release = check_release()
    if (done['mode'] != mode or done['fingerprint'] != protocol['fingerprint'] or
            protocol['entry_sha256'] != release['fullwidth_topk.py'] or
            protocol['helper_sha256'] != release['dev20_h1.py']):
        raise ValueError('Stage digest differs from released worker')
    if mode == 'smoke' and (done['mode'] != 'smoke' or done['epochs'] != 2 or done['resumed'] is not True):
        raise ValueError('Epoch-boundary and resume gate failed')
    if mode == 'measure':
        peak = read(out / 'peak.json')
        if done['mode'] != 'measure' or peak['batch_size'] != 32 or peak['k'] != 32:
            raise ValueError('GPU measurement must exercise full batch and largest K')
        if not 0 < peak['allocated_mib'] <= peak['reserved_mib'] <= ALLOCATOR_LIMIT_MIB:
            raise ValueError('Invalid or excessive measured CUDA peak')
    if mode in ('measure', 'train'):
        artifact, key = ('peak.json', 'peak_sha256') if mode == 'measure' else ('aggregate.csv', 'aggregate_sha256')
        if hashlib.sha256((out / artifact).read_bytes()).hexdigest() != done[key]:
            raise ValueError('Completed stage artifact digest differs')


def run(aggregation, mode, lock):
    out = JOB / aggregation / mode
    out.mkdir(parents=True, exist_ok=True)
    ctx = dict(aggregation=aggregation, mode=mode, output=str(out))
    check_release()
    if (out / 'done.json').exists():
        check_done(out, mode)
        return
    device = 'cpu' if mode == 'smoke' else 'cuda'
    if mode == 'train':
        check_done(JOB / aggregation / 'smoke', 'smoke')
        check_done(JOB / aggregation / 'measure', 'measure')
    command = [sys.executable, '-Bu', str(CODE / 'fullwidth_topk.py'), '--source', str(SOURCE),
               '--output', str(out), '--task', 'asd', '--aggregation', aggregation, '--mode', mode, '--device', device]
    if device == 'cuda':
        command += ['--cap-mib', str(ALLOCATOR_LIMIT_MIB)]
    while True:
        if device == 'cuda':
            while True:
                sample = gpu()
                if sample['free_mib'] >= HEAD_PROCESS_BUDGET_MIB + GPU_HEADROOM_MIB:
                    break
                state('waiting_gpu_memory', gpu=sample, **ctx)
                time.sleep(15)
        started = time.time()
        audit('started', command=command, **ctx)
        peak_proc, minimum_free, yielded = None, None, False
        with (out / 'runner.log').open('a') as log:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            state('running', worker_pid=proc.pid, started_unix=started, **ctx)
            try:
                last_log = 0.0
                while proc.poll() is None:
                    if device == 'cuda':
                        sample = gpu()
                        current = sample['processes'].get(proc.pid)
                        if current is not None:
                            peak_proc = max(current, peak_proc or 0)
                        minimum_free = min(sample['free_mib'], minimum_free if minimum_free is not None else sample['free_mib'])
                        fields = dict(worker_pid=proc.pid, started_unix=started, observed_process_peak_mib=peak_proc,
                                      observed_minimum_free_mib=minimum_free, gpu=sample, **ctx)
                        now = time.time()
                        if now - last_log >= 20 or last_log == 0:
                            audit('sample', **fields)
                            last_log = now
                        state('running', **fields)
                        if (current is not None and current > HEAD_PROCESS_BUDGET_MIB) or sample['free_mib'] < GPU_HEADROOM_MIB:
                            proc.terminate()
                            proc.wait(timeout=30)
                            audit('yielded_own_worker', **fields)
                            if current is not None and current > HEAD_PROCESS_BUDGET_MIB:
                                raise RuntimeError('Own process exceeded the head budget')
                            yielded = True
                            break
                    time.sleep(1 if mode == 'measure' else 3)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=30)
        if yielded:
            time.sleep(15)
            continue
        if proc.returncode != 0:
            raise RuntimeError(f'{aggregation}/{mode}: worker exited {proc.returncode}, see {out}/runner.log')
        check_done(out, mode)
        audit('verified', elapsed_seconds=time.time() - started, observed_process_peak_mib=peak_proc,
              observed_minimum_free_mib=minimum_free, **ctx)
        return


def main():
    os.umask(0o077)
    OPS.mkdir(parents=True, exist_ok=True)
    with (OPS / 'queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            state('waiting_for_released_worker')
            while not (OPS / 'release.json').is_file():
                time.sleep(3)
            release = check_release()
            audit('queue_admitted', release=release, allocator_cap_mib=ALLOCATOR_LIMIT_MIB,
                  process_budget_mib=HEAD_PROCESS_BUDGET_MIB, gpu_headroom_mib=GPU_HEADROOM_MIB)
            failed = {}
            for mode in ('smoke', 'measure', 'train'):
                for aggregation in ('pool', 'flatten'):
                    check_release()
                    if aggregation in failed:
                        audit('skipped_failed_dependency', aggregation=aggregation, mode=mode, failure=failed[aggregation])
                        continue
                    try:
                        run(aggregation, mode, lock)
                    except Exception as exc:
                        failed[aggregation] = dict(mode=mode, reason=repr(exc), failed_at=stamp())
                        audit('aggregation_failed', aggregation=aggregation, **failed[aggregation])
                        save(OPS / 'failed-units.json', failed)
            phase = 'partial_failure' if failed else 'complete'
            state(phase, failed=failed)
            audit(phase, failed=failed)
        except Exception as exc:
            state('failed', error=repr(exc))
            audit('failed', error=repr(exc))
            raise


if __name__ == '__main__':
    main()
