#!/bin/bash
set -eu
umask 077
export FC_DATA_ROOT=/data2/project-user/neurostorm_2d/fc_foundation
export FC_RUNTIME_ROOT="$FC_DATA_ROOT/school_move_3132"
r=$FC_RUNTIME_ROOT;d="$FC_DATA_ROOT/sealed1125"
export FC_SCALE_RUN="$r/runs/task21" FC_CONFIRM_RUN="$r/runs/task22"
export PYTHONPATH="$d/code:$r/ops/task29:$r/ops/task23/radius10-b98c841:$r/ops/task22:$r/ops/task21:$r/ops/task27/repo/scripts/infra27:$r/ops/task27/repo/src/fcfoundation:$r/repo/scripts:$r/repo/src:$FC_DATA_ROOT/gps_baseline_v1_gpu_20261117/deps:$FC_DATA_ROOT/project_20261111/vendor"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 15 ionice -c 3 /home/project-user/neurostorm_2d/.venv/bin/python -u "$d/code/external.py" "$1"
