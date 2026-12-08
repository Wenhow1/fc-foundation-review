#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/task3_baselines30"
repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
export PYTHONPATH="$R/runs/task40:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:${PYTHONPATH:-}"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec 9>"$b/deep.lock"
flock -n 9 || exit 0
for method in bnt brainnetcnn braingnn; do
 nice -n 15 python -u "$b/deep.py" asd "$method" --smoke
done
for task in asd sz_cobre sz_ucla sz_pooled adhd; do
 for method in bnt brainnetcnn braingnn; do
  nice -n 15 python -u "$b/deep.py" "$task" "$method"
 done
done
