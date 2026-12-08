#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
export PYTHONPATH="$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task33:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
export CAP_MIB="${3:-15000}"
core=$(python -c 'import os,sys;ids=sorted(os.sched_getaffinity(0));print(ids[["G1-25","G2-C1","G2-C2","G3","G2-C0","G1-50"].index(sys.argv[1])%len(ids)])' "$1")
if [[ $2 == smoke ]]; then export CUDA_VISIBLE_DEVICES=""; fi
exec taskset -c "$core" python -u "$R/runs/nov24_grid/code/train_grid.py" "$1" "$2"
