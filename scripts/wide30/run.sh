#!/bin/bash
set -eu
umask 077
arm=$1; mode=$2; cap=$3
if [[ -f /root/autodl-tmp/fc/ops/paths.sh && $arm = D1024-2L-seed13 ]]; then
    source /root/autodl-tmp/fc/ops/paths.sh
    b=$R/runs/arch25
    export PYTHONPATH="$b/code:$R/runs/nov24_grid/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$PYTHONPATH"
    export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
    py=python
else
    export FC_RUNTIME_ROOT=/data2/project-user/neurostorm_2d/fc_foundation/school_move_3132
    r=$FC_RUNTIME_ROOT;b=$r/runs/arch25
    export FC_DATA_ROOT=${r%/*} FC_SCALE_RUN=$r/runs/task21 FC_CONFIRM_RUN=$r/runs/task22 FC_MV_MATRICES=$r/ops/task23/radius10-b98c841/matrices
    export PYTHONPATH="$b/code:$b/ext:$r/ops/task31:$r/ops/task32:$r/ops/task29:$r/ops/task23/radius10-b98c841:$r/ops/task22:$r/ops/task21:$r/ops/task27/repo/scripts/infra27:$r/ops/task27/repo/src/fcfoundation:$r/repo/scripts:$r/repo/src:$FC_DATA_ROOT/gps_baseline_v1_gpu_20261117/deps:$FC_DATA_ROOT/project_20261111/vendor"
    export CUDA_VISIBLE_DEVICES=1
    py=/home/project-user/neurostorm_2d/.venv/bin/python
fi
export PYTHONPATH="$b/wide30:$b/seeds29:$b/d1127:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 CAP_MIB=$cap PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ $mode = smoke ]]; then export CUDA_VISIBLE_DEVICES=""; fi
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec nice -n 15 "$py" -u "$b/wide30/wide.py" "$arm" "$mode"
