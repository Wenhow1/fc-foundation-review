#!/bin/bash
set -eu
source /root/autodl-tmp/fc/ops/paths.sh
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22" FC_MV_MATRICES="$R/ops/task23/radius10-b98c841/matrices"
export PYTHONPATH="$R/ops/task29:$R/ops/task23/radius10-b98c841:$R/ops/task22:$R/ops/task21:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec python -u "$R/ops/task31/runner.py" "$@"
