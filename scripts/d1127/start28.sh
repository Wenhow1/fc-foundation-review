#!/bin/bash
set -eu
cd /root/autodl-tmp/fc/runs/arch25
py=/root/autodl-tmp/fc/envs/fc310/bin/python
# Stop only the old placement coordinator. Its already running training/followers are independent.
"$py" - <<'PY'
import os,signal
from pathlib import Path
for f in Path('/proc').glob('[0-9]*/cmdline'):
 try:c=f.read_bytes().split(b'\0')
 except OSError:continue
 if len(c)==3 and c[1] in (b'd1127/dispatch.py',b'/root/autodl-tmp/fc/runs/arch25/d1127/dispatch.py') and Path(f.parent/'cwd').resolve()==Path.cwd():os.kill(int(f.parent.name),signal.SIGTERM)
PY
for a in D1024-1L D512-2L; do
 screen -dmS "night28-$a" bash -c "exec $py d1127/night28.py $a >>logs/night28-$a.log 2>&1"
done
for a in E2 D1024-2L; do
 screen -dmS "night28-read-$a" bash -c "exec 9>slots45/$a-read4.lock; flock -n 9; bash d1127/readout45.sh $a adhd sz_cobre sz_ucla sz_pooled >>logs/$a-read4.log 2>&1"
done
for a in E2 D1024-2L; do
 screen -dmS "night28-asd-$a" bash -c "exec 9>slots45/$a-asd.lock; flock -n 9; bash d1127/await_asd.sh $a >>logs/$a-asd.log 2>&1"
done
screen -dmS night28-observe512 bash -c "exec 9>d1127/observe512.lock; flock -n 9; exec $py d1127/observe.py $PWD D512-2L >>logs/D512-observe.log 2>&1"
sleep 3
ls ../../queue/active
screen -ls | grep night28 || true
tail -5 logs/E2-read4.log
