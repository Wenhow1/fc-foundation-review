#!/bin/bash
set -eu
umask 077
b=/root/autodl-tmp/fc/runs/arch25
d="$b/tonight01"
exec 9>"$d/dispatch.lock"
flock -n 9 || exit 0
source /root/autodl-tmp/fc/ops/paths.sh
for arm in M3-seed12 M3-seed13 D512-E21; do
 mkdir -p "$b/$arm"
 bash "$d/run.sh" "$arm" leak
 bash "$d/run.sh" "$arm" smoke
 bash "$d/run.sh" "$arm" smoke
 python -c 'import json,sys; assert json.load(open(sys.argv[1]))==dict(epoch=2,updates=4)' "$b/$arm/smoke/done.json"
done
exec python -u "$d/dispatch.py"
