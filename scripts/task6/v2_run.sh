#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
: "${FC_V2_RUNTIME:=/root/autodl-tmp/fc}"
if [[ -f "$FC_V2_RUNTIME/ops/paths.sh" ]]; then
    source "$FC_V2_RUNTIME/ops/paths.sh"
    py=python
else
    R="$FC_V2_RUNTIME"
    export FC_RUNTIME_ROOT="$R" FC_DATA_ROOT="${R%/*}" FC_MV_MATRICES="$R/ops/task23/radius10-b98c841/matrices"
    export PYTHONPATH="$R/runs/arch25/ext:$R/ops/task31:$R/ops/task32:$R/ops/task23/radius10-b98c841:$R/repo/scripts:$R/repo/src:$FC_DATA_ROOT/gps_baseline_v1_gpu_20261117/deps:$FC_DATA_ROOT/project_20261111/vendor"
    py=/home/project-user/neurostorm_2d/.venv/bin/python
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
b="$R/runs/arch25"
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
export PYTHONPATH="$here/deps-2216:$b/code:$R/runs/nov24_grid/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
entry=v2_train.py
if [[ "$1" == design-queue ]]; then entry=design_queue.py; shift; fi
if [[ "$1" == await-nosim ]]; then entry=await_nosim.py; shift; fi
if [[ "${1:-}" == measure || "${1:-}" == diagnostic || "${1:-}" == train ]]; then
    : "${V2_GPU_BUDGET_MIB:?supply the admitted process budget}"
    entry=v2_device.py
fi
# The AutoDL design lanes share one card. Serialize their short peak measurements;
# training proceeds concurrently under its separately admitted allocator cap.
if [[ "${1:-}" == measure && "$R" == /root/autodl-tmp/fc ]]; then
    exec flock -x "$R/runs/task6/.gpu0-measure.lock" nice -n 10 "$py" -u "$here/$entry" "$@"
fi
exec nice -n 10 "$py" -u "$here/$entry" "$@"
