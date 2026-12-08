#!/usr/bin/env bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
D="$R/runs/task30"
export PYTHONPATH="$D/repo/scripts/task30:$D/repo/scripts/downstream24:$D/repo/scripts:$D/repo/src:$D/deps:$PYTHONPATH"
cd "$D"
exec python -u "$D/repo/scripts/task30/repair/$1.py" "${@:2}"
