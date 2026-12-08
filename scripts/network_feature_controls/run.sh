#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
base="$R/runs/network_feature_controls"
repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22" FC_SCALE_DATA_SHA=b235353236478c2ca53512ed0270cd663998273ee772c5923945abdb12aaf7b4
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
shared="$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps"
if [[ "$1" == extract ]]; then
  export PYTHONPATH="$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/src/fcfoundation:$shared:$PYTHONPATH"
  shift
  exec nice -n 15 python -u "$base/code/inputs_control.py" "$@"
fi
export PYTHONPATH="$R/runs/task40:$shared:$PYTHONPATH"
exec nice -n 15 python -u "$base/code/score_controls.py" "$@"
