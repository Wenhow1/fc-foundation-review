#!/bin/bash
set -eu
export FC_RUNTIME_ROOT=/data2/project-user/neurostorm_2d/fc_foundation/school_move_3132
r=$FC_RUNTIME_ROOT
export FC_DATA_ROOT=${r%/*} FC_SCALE_RUN=$r/runs/task21 FC_CONFIRM_RUN=$r/runs/task22 FC_MV_MATRICES=$r/ops/task23/radius10-b98c841/matrices
export PYTHONPATH=$r/ops/task31:$r/ops/task32:$r/ops/task29:$r/ops/task23/radius10-b98c841:$r/ops/task22:$r/ops/task21:$r/ops/task27/repo/scripts/infra27:$r/ops/task27/repo/src/fcfoundation:$r/repo/scripts:$r/repo/src:$FC_DATA_ROOT/gps_baseline_v1_gpu_20261117/deps:$FC_DATA_ROOT/project_20261111/vendor
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
export PYTHONPATH="$r/runs/arch25/code:$r/runs/arch25/ext:$PYTHONPATH"
umask 077
export CUDA_VISIBLE_DEVICES="$3" CAP_MIB="$4"
exec nice -n 15 /home/project-user/neurostorm_2d/.venv/bin/python -u "$r/runs/arch25/edge26/edges.py" "$1" "$2"
