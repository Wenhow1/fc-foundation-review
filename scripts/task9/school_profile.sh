#!/usr/bin/env bash
set -euo pipefail
umask 077
jobdir=$(cd "$(dirname "$0")" && pwd)
here="$jobdir/../task7-stable"
R=/data2/project-user/neurostorm_2d/fc_foundation/school_move_3132
export FC_V2_RUNTIME="$R" FC_RUNTIME_ROOT="$R" FC_DATA_ROOT="${R%/*}" FC_MV_MATRICES="$R/ops/task23/radius10-b98c841/matrices"
export PYTHONPATH="$here:$R/runs/arch25/ext:$R/ops/task31:$R/ops/task32:$R/ops/task23/radius10-b98c841:$R/repo/scripts:$R/repo/src:$FC_DATA_ROOT/gps_baseline_v1_gpu_20261117/deps:$FC_DATA_ROOT/project_20261111/vendor"
b="$R/runs/arch25"
source <(sed -n '/^export FC_SCALE_RUN=/,/^cd /p' "$here/v2_run.sh")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec nice -n 12 /home/project-user/neurostorm_2d/.venv/bin/python -Bu "$jobdir/$1" "${@:2}"
