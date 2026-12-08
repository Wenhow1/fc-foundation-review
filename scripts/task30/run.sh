#!/usr/bin/env bash
set -eu
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
taskdir=/root/autodl-tmp/fc/runs/task30
repo="$taskdir/repo"
export PYTHONPATH="$repo/scripts/downstream24:$repo/scripts:$repo/src:$taskdir/deps:$PYTHONPATH"
cd "$taskdir"
exec python -u "$repo/scripts/task30/$1.py" "${@:2}"
