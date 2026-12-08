#!/bin/bash
set -eu
umask 077
export FC_DATA_ROOT=/data2/project-user/neurostorm_2d/fc_foundation
r=$FC_DATA_ROOT/school_move_3132
export PYTHONPATH="$r/repo/scripts:$r/repo/src:$FC_DATA_ROOT/gps_baseline_v1_gpu_20261117/deps:$FC_DATA_ROOT/project_20261111/vendor"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 19 /home/project-user/neurostorm_2d/.venv/bin/python -Bu "$FC_DATA_ROOT/task6/supervised-depth/$1" "${@:2}"
