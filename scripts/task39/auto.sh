#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
export TASK38_OPS="$R/ops/task39/reference38"
export TASK39_ROOT="$R/runs/task39"
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
export PYTHONPATH="$R/ops/task38:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec python -u "$R/ops/task39/train39.py" "$@"
