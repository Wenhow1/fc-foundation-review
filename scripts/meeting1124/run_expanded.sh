#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
d="$R/runs/fusion_expanded"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22" FC_MV_MATRICES="$R/ops/task23/radius10-b98c841/matrices"
export PYTHONPATH="$R/ops/task31:$R/ops/task29:$R/ops/task23/radius10-b98c841:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
for mode in smoke smoke smoke formal; do
 nice -n 15 python -u "$d/code/fusion_expanded.py" "$mode"
 if [[ $mode == formal ]]; then test -s "$d/formal/result.json"; fi
done
