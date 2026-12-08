"""Single AutoDL owner for E22. Gate training on the measured peak and collect frozen readouts."""
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/fc')
BASE = ROOT/'runs/arch25'
ARM = BASE/'E22'
QUEUE = ROOT/'queue'
sys.path.insert(0, str(QUEUE))
from submit import submit


def read(path):
    return json.loads(path.read_text())


def status(phase, **fields):
    path = ARM/'dispatch.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(phase=phase, time=time.strftime('%F %T %z'), **fields), indent=2))
    tmp.replace(path)


def space():
    return shutil.disk_usage(BASE).free >= 3*2**30 and not (QUEUE/'disk_pause').exists()


def ticket(stage, cap):
    name = 'width22-E22-' + stage
    job = dict(id=name, priority='P4', reserve_mib=cap+1536, cwd=str(BASE),
               argv=['bash', str(BASE/'width22/run.sh'), 'E22', stage, str(cap)],
               requires_file=str(ARM/'measure_gate.json') if stage=='measure' else None,
               pace_file=None, reference_seconds=None)
    submit(job)
    return QUEUE/'receipts'/(name+'.json')


def wait_receipt(path):
    while not path.is_file():
        time.sleep(30)
    if read(path)['returncode'] != 0:
        raise RuntimeError(f'{path.stem} exited unsuccessfully')


def run():
    lock = (ARM/'dispatch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert read(ARM/'smoke/done.json') == dict(epoch=2, updates=4)
    assert len(read(ARM/'smoke/epochs.json')['history']) == 2
    measure = ticket('measure', 20000)
    status('waiting_for_E21_and_capacity', ticket=measure.stem)
    while not (BASE/'E21/train/done.json').is_file() or not space():
        time.sleep(30)
    assert read(BASE/'E21/train/done.json') == dict(epoch=20, updates=82260)
    (ARM/'measure_gate.json').write_text('{"ready":true}\n')
    status('waiting_for_measurement', ticket=measure.stem)
    wait_receipt(measure)
    peak = read(ARM/'measure/capacity.json')['peak_MiB']
    cap = math.ceil((peak*1.2+512)/128)*128
    while not space():
        time.sleep(30)
    train = ticket('train', cap)
    status('training_ticket', ticket=train.stem, peak_MiB=peak, cap_MiB=cap)
    wait_receipt(train)
    assert read(ARM/'train/done.json') == dict(epoch=20, updates=82260)
    status('frozen_readouts')
    subprocess.run(['bash', str(BASE/'code/readout.sh'), 'E22'], check=True)
    subprocess.run(['bash', str(BASE/'code/sites_full.sh'), 'E22'], check=True)
    import numpy as np
    shapes = {task: list(np.load(BASE/'private/E22'/task/'features.npy', mmap_mode='r').shape)
              for task in ('asd','adhd','sz_cobre','sz_ucla','sz_pooled')}
    assert shapes['asd'] == [917,116*1024]
    epochs = read(ARM/'train/epochs.json')['history']
    report = dict(parameters=read(ARM/'train/metadata.json')['parameters'],
                  capacity_test_MiB=peak, **read(ARM/'train/resources.json'),
                  epoch_seconds=[r['seconds'] for r in epochs], flattened_feature_shapes=shapes,
                  metrics=read(BASE/'reports/allmetrics-E22.json'))
    path = BASE/'reports/width22.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(path)
    status('complete')


if __name__ == '__main__':
    os.umask(0o077)
    try:
        run()
    except BlockingIOError:
        raise
    except Exception as error:
        status('requires_review', error=str(error))
        raise
