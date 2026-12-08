#!/bin/bash
set -eu
source /root/autodl-tmp/fc/ops/paths.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
export PYTHONPATH="$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task33:$R/ops/task38:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
if [[ "$2" == smoke ]]; then export CUDA_VISIBLE_DEVICES=""; fi
export CAP_MIB="${3:-14080}"
exec taskset -c "$(python -c 'import os; import sys; ids=sorted(os.sched_getaffinity(0)); print(ids[["holdV4","holdV0","mask25","mask75"].index(sys.argv[1])%len(ids)])' "$1")" python -u "$R/runs/atlas_mask_screen/code/worker_screen.py" "$1" "$2"
