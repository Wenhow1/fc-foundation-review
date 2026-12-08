#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
repo="$R/runs/task30/repo"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="${FC37_MODULE_PATH:+$FC37_MODULE_PATH:}$R/runs/task37/code:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 15 python -u "$R/runs/task37/supplement/code/$1.py" "${@:2}"
