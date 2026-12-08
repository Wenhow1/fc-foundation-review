#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"; repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
shared="$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
export PYTHONPATH="$b/code:$R/runs/task40:$R/runs/task33_downstream/code:$shared"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 15 python -u "$b/code/sites_full.py" "$@"
