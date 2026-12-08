#!/bin/bash
set -eu
export FC_RUNTIME_ROOT=/data2/project-user/neurostorm_2d/fc_foundation/school_move_3132
r=$FC_RUNTIME_ROOT
export FC_DATA_ROOT=${r%/*} FC_SCALE_RUN=$r/runs/task21 FC_CONFIRM_RUN=$r/runs/task22 FC_MV_MATRICES=$r/ops/task23/radius10-b98c841/matrices
export PYTHONPATH=$r/ops/task31:$r/ops/task32:$r/ops/task29:$r/ops/task23/radius10-b98c841:$r/ops/task22:$r/ops/task21:$r/ops/task27/repo/scripts/infra27:$r/ops/task27/repo/src/fcfoundation:$r/repo/scripts:$r/repo/src:$FC_DATA_ROOT/gps_baseline_v1_gpu_20261117/deps:$FC_DATA_ROOT/project_20261111/vendor
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
export PYTHONPATH="$r/runs/arch25/code:$r/runs/arch25/ext:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=1 CAP_MIB=${2:-9472}
read -r free temp < <(nvidia-smi -i 1 --query-gpu=memory.free,temperature.gpu --format=csv,noheader,nounits | tr -d ,)
test "$temp" -lt 80 && test "$free" -ge $(( CAP_MIB + 1024 )) || exit 8
uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
own=0
while IFS=, read -r gpu pid mem; do
 if [[ "$gpu" == "$uuid" && "$(ps -o user= -p "$((pid))" | xargs)" == "$USER" ]]; then own=$(( own + mem )); fi
done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits)
test $(( own + CAP_MIB )) -le 10240
exec nice -n 15 /home/project-user/neurostorm_2d/.venv/bin/python -u "$r/runs/arch25/ext/extension.py" E10b "$1"
