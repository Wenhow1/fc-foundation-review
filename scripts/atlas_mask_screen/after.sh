#!/bin/bash
set -euo pipefail
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b=$R/runs/atlas_mask_screen
cd "$b"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>"$1.finish.lock"
flock -n 9 || exit 0
if [[ $1 == hold ]]; then
 for ep in 10 20; do
  for a in V4 V0; do
   while [[ ! -f "hold$a/train/${a}_11/epoch_0${ep}.pt" ]]; do sleep 30; done
  done
  python code/readout.py hold "$ep"
 done
elif [[ $1 == mask ]]; then
 for a in mask25 mask75; do
  d="$b/$a/train/X0"
  while [[ ! -f "$d/done.json" ]]; do sleep 30; done
  repo="$R/runs/task30/repo"
  export PYTHONPATH="$R/ops/task38:$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:$PYTHONPATH"
  (cd "$R/runs/task30" && nice -n 15 python "$R/ops/task38/probe38.py" "$d")
 done
 python code/readout.py mask
fi
