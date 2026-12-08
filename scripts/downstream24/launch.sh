#!/usr/bin/env bash
set -eu
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
export FC_DATA_ROOT="${FC_DATA_ROOT:-/data2/project-user/neurostorm_2d/fc_foundation}"
export PYTHONPATH="$repo/scripts:$repo/src:$FC_DATA_ROOT/project_20261111/vendor:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
exec nice -n 15 "${FC_PYTHON:-$HOME/neurostorm_2d/.venv/bin/python}" "$repo/scripts/downstream24/evaluate.py" "$@"
