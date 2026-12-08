"""Run and verify the two seed-12 CPU checks before GPU admission."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess

import torch

from seed12 import LONG, REFERENCES

D = Path(__file__).resolve().parent


def check(tag):
    job = D / 'jobs' / tag
    job.mkdir(parents=True, exist_ok=True)
    folder = job / 'smoke'
    verified = folder / 'restore-verified.json'
    if verified.is_file() or (job / 'failed.json').is_file():
        return
    entry = 'train_abcd19.py' if tag == LONG else 'train_identity17.py'
    try:
        with (job / 'smoke.log').open('a') as log:
            for epoch in (1, 2):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', THROUGH=str(epoch))
                subprocess.run(['bash', str(D / 'run.sh'), entry, tag, 'smoke'],
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        checkpoint = torch.load(folder / 'last.pt', map_location='cpu', mmap=True, weights_only=False)
        assert checkpoint['config']['task11'] == tag and checkpoint['config']['seed'] == 12
        subprocess.run(['bash', str(D / 'run.sh'), 'verify_smoke.py', str(folder)], check=True)
    except Exception as error:
        (job / 'failed.json').write_text(json.dumps({'mode': 'cpu-gate', 'reason': str(error)}))
        raise


if __name__ == '__main__':
    os.umask(0o077)
    with (D / 'preflight-seed12.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(check, REFERENCES))
