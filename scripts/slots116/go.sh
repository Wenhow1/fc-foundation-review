#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
a="$R/runs/arch25"
repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
export PYTHONPATH="$a/cgrid30:$a/d1127:$a/code:$R/runs/nov24_grid/code:$R/runs/any_atlas/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$R/runs/task37/code:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 15 python -u "$a/slots116/$1.py" "${@:2}"
