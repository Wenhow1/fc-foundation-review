#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
op="$R/ops/task23/radius10-b98c841"
export FC_SCALE_RUN="$R/runs/task21" FC_MV_RUN="$R/runs/task23"
export FC_MV_MATRICES="$op/matrices" FC_FINE_MATRICES="$op/fine_scale/matrices" FC_MV_CHECK="$op/checks"
export FC_MV_LEDGER="$R/ops/task23/ledger" PYTHONPATH="$op:$R/ops/task21:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
case "${1:-queue}" in
    coarse-check) export CUDA_VISIBLE_DEVICES="" FC_CHECK_MODE=all; exec nice -n 10 python -u "$op/check23.py";;
    fine-check) export CUDA_VISIBLE_DEVICES=""; exec nice -n 10 python -u "$op/check_fine.py";;
    rows) export CUDA_VISIBLE_DEVICES=""; exec nice -n 10 python -u "$op/rowcheck.py";;
    queue) exec python -u "$op/queue23.py";;
    *) exit 2;;
esac
