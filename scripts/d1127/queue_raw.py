"""Resume CPU gates and wait for both C28 training endpoints before GPU dispatch."""
import math
import subprocess
from dispatch import b, job, read, wait, follow, record

arm = 'D1024-raw'
out = b / arm
out.mkdir(exist_ok=True)
record(out, {'stage': 'CPU checks'})
for stage in ('leak', 'smoke', 'smoke'):
    if stage == 'smoke' and (out/'smoke/done.json').exists():
        continue
    subprocess.run(['bash', str(b/'d1127/run.sh'), arm, stage], check=True)
assert read(out/'checks.json')['cells'] == 26
assert read(out/'smoke/done.json') == {'epoch': 2, 'updates': 4}
record(out, {'stage': 'waiting for C28-edge and C28-net'})
for predecessor in ('C28-edge', 'C28-net'):
    assert wait(b/predecessor/'train/done.json') == {'epoch': 20, 'updates': 82260}
assert wait(job(arm, 'measure', 18432))['returncode'] == 0
peak = read(out/'measure/capacity.json')['peak_MiB']
budget = math.ceil((peak*1.2+512)/128)*128
assert wait(job(arm, 'train', budget))['returncode'] == 0
assert read(out/'train/done.json') == {'epoch': 20, 'updates': 82260}
follow(arm)
