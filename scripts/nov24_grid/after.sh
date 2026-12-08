#!/bin/bash
set -euo pipefail
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
arm=$1
base="$R/runs/nov24_grid"
repo="$R/runs/task30/repo"
export FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
shared="$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
exec 9>"$base/$arm/probe.lock"
flock -n 9 || exit 0
while [[ ! -e "$base/$arm/train/done.json" ]]; do sleep 20; done
python "$base/code/probes.py" recon "$arm"
# Two independent CPU slots; every probe uses one BLAS/PyTorch thread.
while true; do
 exec 8>"$base/probe-slot-1.lock"; if flock -n 8; then break; fi
 exec 8>"$base/probe-slot-2.lock"; if flock -n 8; then break; fi
 sleep 15
done
for t in asd adhd sz_cobre sz_ucla sz_pooled; do
 PYTHONPATH="$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$shared" python "$base/code/probes.py" extract "$arm" "$t"
 PYTHONPATH="$R/runs/task40:$shared" python "$base/code/probes.py" fit "$arm" "$t"
done
PYTHONPATH="$R/runs/task40:$shared" python "$base/code/probes.py" score "$arm"
