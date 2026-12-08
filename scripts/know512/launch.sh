#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"
cd "$b"
arms=(KFull KSelect KRandom)
prior=(E21)
lock=know512/start.lock
exec 9>"$lock"
flock -n 9
space_ok() { [[ $(df -B1 --output=avail "$b" | tail -1) -ge 3221225472 && ! -f "$R/queue/disk_pause" ]]; }
for a in "${arms[@]}"; do
 until space_ok; do sleep 30; done
 bash know512/run.sh "$a" leak
 if [[ ! -f "$a/smoke/done.json" ]]; then
   bash know512/run.sh "$a" smoke
   bash know512/run.sh "$a" smoke
 fi
 python -c "import json;assert json.load(open('$a/smoke/done.json'))==dict(epoch=2,updates=4)"
done
for group in "${prior[@]}"; do until [[ -s "$group/train/done.json" ]]; do sleep 30; done; done
for a in "${arms[@]}"; do
 python know512/submit_edge.py "$a" measure
 until [[ -f "$R/queue/receipts/know512-$a-measure.json" ]]; do sleep 10; done
 python know512/submit_edge.py "$a" train
done
