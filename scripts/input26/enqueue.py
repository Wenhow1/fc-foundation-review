"""Append gated P4 tickets to the existing AutoDL dispatcher, safe to restart."""
import fcntl
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path('/root/autodl-tmp/fc/runs/arch25')
QUEUE = ROOT.parent.parent / 'queue'
sys.path.insert(0, str(QUEUE))
from submit import submit

ARMS = [f'E{i}' for i in range(13, 18)]
OLDER = ['E10','E10b','E11','E12']


def read(path):
    return json.loads(path.read_text())


def ticket(arm, stage, budget, gate):
    name = f'arch26-{arm}-{stage}'
    submit(dict(id=name,priority='P4',reserve_mib=budget+1536,cwd=str(ROOT),
                argv=['bash',str(ROOT/'input26/run.sh'),arm,stage,str(budget)],
                requires_file=str(gate),pace_file=None,reference_seconds=None))


def main():
    lock = (ROOT/'input26/enqueue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gate = ROOT/'input26/prior-arms-started'
    while True:
        if all((ROOT/a/'train/steps_01.jsonl').exists() for a in OLDER):
            gate.touch(exist_ok=True)
        for arm in ARMS:
            if not (ROOT/'input26'/f'{arm}.passed').exists():
                break
            smoke = read(ROOT/arm/'smoke/done.json')
            assert smoke['epoch'] == 2 and smoke['updates'] == 4
            ticket(arm,'measure',12032,gate)
            receipt = QUEUE/'receipts'/f'arch26-{arm}-measure.json'
            if receipt.exists() and read(receipt)['returncode'] == 0:
                peak = read(ROOT/arm/'measure/capacity.json')['peak_MiB']
                cap = math.ceil((peak*1.2+512)/128)*128
                ticket(arm,'train',cap,gate)
        if all((QUEUE/'jobs'/f'arch26-{a}-train.json').exists() for a in ARMS):
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
