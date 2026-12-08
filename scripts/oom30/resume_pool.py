"""Restart the existing school workers in isolated systemd slices after the shared OOM."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from unittest.mock import patch

BASE = Path('/data2/project-user/neurostorm_2d/fc_foundation/abide2_fmriprep_admission')
WORKERS = 'fc-prepworkers.slice'
settings = {'ordinary': BASE/'code/prep_only_1127.py', 'retry': BASE/'oom30/retry.py',
            'qc': BASE/'oom30/qc.py'}
mode = sys.argv[1]
entry = settings[mode]
sys.path.insert(0, str(entry.parent))
sys.argv = [str(entry)]
os.chdir(BASE)
original_popen = subprocess.Popen

def launch(args, *pos, **kw):
    if isinstance(args, list) and args and args[0] in ('systemctl','systemd-run'):
        args=[WORKERS if a=='app.slice' else '--slice='+WORKERS if a=='--slice=app.slice' else a for a in args]
    return original_popen(args,*pos,**kw)

if mode=='retry':
    # Let the ordinary queue proceed while the 32 GiB pilot cannot fit even on
    # its own. The original controller drains existing workers before the pilot.
    while True:
        mem=Path('/proc/meminfo').read_text().splitlines()
        available=int(next(row for row in mem if row.startswith('MemAvailable:')).split()[1])*1024
        if available>=40*2**30:break
        print('Waiting for the 32 GiB pilot and 8 GiB host reserve',flush=True)
        time.sleep(60)
with patch.object(subprocess,'Popen',launch):
    if mode=='ordinary':
        import prep_only_1127 as pool
        # Recover with a single ordinary participant while the 20-case
        # calibration is also using host memory.
        pool.SLOTS=pool.SLOTS[:1]
        pool.pool(False)
    else:runpy.run_path(str(entry),run_name='__main__')
