#!/bin/bash
set -eu
umask 077
export FC_DATA_ROOT=/data2/project-user/neurostorm_2d/fc_foundation
cd "$FC_DATA_ROOT/network_feature_controls"
export PYTHONPATH="$FC_DATA_ROOT/task24_downstream/repo/scripts/downstream24"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ulimit -v 10485760
exec nice -n 15 /home/project-user/neurostorm_2d/.venv/bin/python -u "code/$1.py" "${@:2}"
