"""Write measured launch and first complete epoch receipts on the GPU host."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time

ROOT = Path('/root/autodl-tmp/fc/runs/nov24_grid')
BEIJING = timezone(timedelta(hours=8))
COUNTS = {'G1-25': 1028, 'G1-50': 2057, 'G2-C0': 4113,
          'G2-C1': 4113, 'G2-C2': 4113, 'G3': 4113}


def read(path):
    return json.loads(path.read_text())


def sample(arm, people):
    train = ROOT / arm / 'train'
    output = ROOT / 'reports' / (arm + '_launch.json')
    if output.exists():
        return True
    pace = train / 'pace.json'
    epochs = train / 'epochs.json'
    if not pace.exists():
        return False
    completed = read(epochs)['history'] if epochs.exists() else []
    speed = read(pace)
    step = int(speed['step'])
    elapsed = float(completed[0]['seconds'] if completed else speed['seconds'])
    now = datetime.now(BEIJING)
    remaining_epochs = 20 - max(len(completed), step / people)
    result = dict(arm=arm, host='AutoDL RTX 5090', measured_at=now.isoformat(), step=step,
                  people_per_epoch=people, complete_epochs=len(completed),
                  epoch_seconds=elapsed, includes_epoch_validation=bool(completed),
                  training_eta_beijing=(now + timedelta(seconds=max(0, remaining_epochs)*elapsed)).isoformat(),
                  capacity_test_peak_MiB=read(ROOT / arm / 'measure/capacity.json')['peak_MiB'])
    target = output if completed else train / 'launch_estimate.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    os.replace(temporary, target)
    return bool(completed)


if __name__ == '__main__':
    while True:
        outcomes = []
        for arm, people in COUNTS.items():
            try:
                outcomes.append(sample(arm, people))
            except (FileNotFoundError, json.JSONDecodeError):
                outcomes.append(False)
        if all(outcomes):
            break
        time.sleep(45)
