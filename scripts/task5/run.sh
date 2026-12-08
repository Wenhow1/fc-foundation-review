#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"
export PYTHONPATH="$b/know512:$b/tonight01:$b/follow30:$b/edge26:$b/seeds29:$b/d1127:$b/code:$R/runs/nov24_grid/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CAP_MIB="${3:-10240}"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
case "$2" in leak|smoke) export CUDA_VISIBLE_DEVICES="";; esac
exec nice -n 15 python -u "$b/task5/experiment5.py" "$1" "$2"
