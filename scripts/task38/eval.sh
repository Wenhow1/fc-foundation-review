#!/usr/bin/env bash
set -eu
source /root/autodl-tmp/fc/ops/paths.sh
arm=$1
case "$arm" in
    X0|X1|X2|X3|X1R|X2R|X3R) task=38; probe=probe38.py ;;
    K1|K1P|K1r|K1-f|K1-a) task=39; probe=probes39.py ;;
    *) echo "Unknown evaluation arm: $arm" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="" TASK39_ROOT="$R/runs/task39"
export FC37_MODULE_PATH="$R/ops/task$task:$R/ops/task38"
dest="$R/runs/task$task/$arm"
repo="$R/runs/task30/repo"
bash "$R/runs/task37/supplement/code/run.sh" launch --root "$dest/shared" --checkpoint "$dest/last.pt" --factory "factory$task:load"
export PYTHONPATH="$FC37_MODULE_PATH:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
cd "$R/runs/task30"
PYTHONPATH="$R/runs/task37/code:$PYTHONPATH" nice -n 15 python "$R/ops/task38/transfer38.py" "$dest"
if [ "$task" = 39 ]; then python "$R/ops/task39/label_downstream.py" "$dest/shared/reports"; fi
nice -n 15 python "$R/ops/task$task/$probe" "$arm"
touch "$dest/evaluated.ok"
