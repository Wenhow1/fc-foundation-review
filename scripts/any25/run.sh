#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
export PYTHONPATH="$b/code:$R/runs/nov24_grid/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
export CAP_MIB="${3:-12000}"
if [[ $2 == smoke || $2 == leak ]]; then export CUDA_VISIBLE_DEVICES=""; fi
if [[ $2 == adapt* ]]; then
 if [[ $2 == adapt-test ]]; then export CUDA_VISIBLE_DEVICES=""; exec nice -n 15 python "$b/ext/adapt.py" --test; fi
 exec nice -n 15 python "$b/ext/adapt.py"
fi
exec nice -n 15 python -u "$b/ext/extension.py" "$1" "$2"
