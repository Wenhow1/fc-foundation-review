#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"; repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
shared="$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
for arm in E2 D512-2L D1024-2L; do
    for task in sz_cobre asd adhd sz_ucla sz_pooled; do
        printf '%s %s %s\n' "$(date -Is)" "$arm" "$task"
        PYTHONPATH="$b/d1127:$b/code:$R/runs/nov24_grid/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$shared" nice -n 15 python -u "$b/stress29/s4_features.py" "$arm" "$task"
        PYTHONPATH="$b/code:$R/runs/task40:$R/runs/task33_downstream/code:$shared" nice -n 15 python -u "$b/stress29/s4_fit.py" "$arm" "$task"
    done
done
