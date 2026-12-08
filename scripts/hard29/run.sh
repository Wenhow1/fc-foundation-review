#!/bin/bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
op="$R/ops/task29_hard"
old="$R/ops/task23/radius10-b98c841"
export FC_MV_RUN="$R/runs/task29_hard" FC_SCALE_RUN="$R/runs/task21"
export FC_MV_MATRICES="$old/matrices" FC_FINE_MATRICES="$old/fine_scale/matrices" FC_MV_CHECK="$old/checks"
export PYTHONPATH="$op:$old:$R/ops/task22:$R/ops/task21:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec python -u "$op/$1.py" "${@:2}"
