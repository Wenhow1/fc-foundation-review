#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
op="$R/ops/task29"
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22" FC_SCALE_DATA_SHA=b235353236478c2ca53512ed0270cd663998273ee772c5923945abdb12aaf7b4
export PYTHONPATH="$op:$R/ops/task22:$R/ops/task21:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec python -u "$op/$1.py" "${@:2}"
