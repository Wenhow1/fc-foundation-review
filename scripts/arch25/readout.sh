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
if [[ "$1" == freeze || "$1" == V4_* ]]; then exec nice -n 15 python "$b/code/readouts.py" "$1"; fi
arm=$1
for t in asd adhd sz_cobre sz_ucla sz_pooled; do
 PYTHONPATH="$b/code:$R/runs/nov24_grid/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$shared" nice -n 15 python "$b/code/extract_screen.py" "$arm" "$t"
 nice -n 15 python "$b/code/readouts.py" fit "$arm" "$t"
done
exec nice -n 15 python "$b/code/readouts.py" "$arm"
