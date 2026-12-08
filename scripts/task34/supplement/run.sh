#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22" FC_SCALE_DATA_SHA=b235353236478c2ca53512ed0270cd663998273ee772c5923945abdb12aaf7b4
export PYTHONPATH="$R/ops/task29:$R/ops/task22:$R/ops/task21:$repo/scripts/task34:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 10 python -u "$repo/scripts/task34/supplement/$1.py" "${@:2}"
