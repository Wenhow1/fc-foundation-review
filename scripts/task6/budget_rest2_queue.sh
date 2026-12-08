#!/usr/bin/env bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$R/runs/task6-budget-rest2-1203"
exec 9>queue.lock
flock -n 9
stage() {
    echo "{\"stage\":\"$1\",\"time\":$(date +%s)}" > queue.tmp
    mv queue.tmp queue.json
}
trap 'stage failed' ERR
if test -f aggregate.json; then
    stage complete
    exit 0
fi
if ! test -f reference-complete.json; then
    stage reference
    python -Bu budget_rest2.py reference --smoke
    python -Bu budget_rest2.py reference
fi
stage waiting_for_budget_and_development_readout
python -Bu budget_rest2_dependency.py
stage budget_scoring
python -Bu budget_rest2.py budget --smoke
python -Bu budget_rest2.py budget
stage complete
