#!/bin/bash
set -eu
source /root/autodl-tmp/fc/ops/paths.sh
export TASK39_ROOT="$R/runs/task39" CUDA_VISIBLE_DEVICES=""
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
repo="$R/runs/task30/repo"
export PYTHONPATH="$R/ops/task38:$R/ops/task39/reference38:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$R/runs/task30/deps:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 15 python -u "$R/ops/task39/check_readout.py"
