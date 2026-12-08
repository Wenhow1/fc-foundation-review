#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/any_atlas"; repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
export PYTHONPATH="$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$R/runs/task37/code:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
for seed in 11 12 13; do
 for task in sz_cobre sz_ucla sz_pooled adhd asd; do
  echo "$seed $task $1" >"$b/$1.status"
  if [[ $1 == features ]]; then nice -n 15 python -u "$b/code/any_features.py" "$seed" "$task"
  else
   until test -f "$b/s$seed/$task/ready.json"; do sleep 20; done
   nice -n 15 python -u "$b/code/any_fits.py" "$seed" "$task"
  fi
 done
done
echo complete >"$b/$1.status"
