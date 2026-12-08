#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"
cd "$b"
arms=(E18 E19 E20)
prior=(E13 E14 E15 E16 E17)
lock=edge26/start.lock
if [[ ${1:-} == E21 ]]; then arms=(E21); prior=(E18 E19 E20); lock=edge26/start-E21.lock; fi
if [[ ${1:-} == E20 ]]; then arms=(E20); fi
exec 9>"$lock"
flock -n 9
space_ok() { [[ $(df -B1 --output=avail "$b" | tail -1) -ge 3221225472 && ! -f "$R/queue/disk_pause" ]]; }
for a in "${arms[@]}"; do
 until space_ok; do sleep 30; done
 bash edge26/run.sh "$a" leak
 if [[ ! -f "$a/smoke/done.json" ]]; then
   bash edge26/run.sh "$a" smoke
   bash edge26/run.sh "$a" smoke
 fi
 python -c "import json;assert json.load(open('$a/smoke/done.json'))==dict(epoch=2,updates=4)"
done
for group in "${prior[@]}"; do until [[ -s "$group/train/done.json" ]]; do sleep 30; done; done
for a in "${arms[@]}"; do
 python edge26/submit_edge.py "$a" measure
 until [[ -f "$R/queue/receipts/edge26-$a-measure.json" ]]; do sleep 10; done
 python edge26/submit_edge.py "$a" train
done
