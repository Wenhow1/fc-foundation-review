#!/bin/bash
set -euo pipefail
umask 077
source /root/autodl-tmp/fc/ops/paths.sh
b="$R/runs/arch25"; repo="$R/runs/task30/repo"; d="$b/task5"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FC_SCALE_RUN="$R/runs/task21" FC_CONFIRM_RUN="$R/runs/task22"
shared="$repo/scripts/task30:$repo/scripts/downstream24:$repo/scripts:$repo/src:$R/runs/task30/deps:${PYTHONPATH:-}"
trainpath="$d:$b/know512:$b/follow30:$b/edge26:$b/seeds29:$b/d1127:$b/code:$R/runs/nov24_grid/code:$R/ops/task29:$R/ops/task22:$R/ops/task21:$R/ops/task27/repo/scripts/infra27:$R/ops/task27/repo/src/fcfoundation:$shared"
export PYTHONPATH="$b/code:$R/runs/task40:$R/runs/task33_downstream/code:$shared"
cd "$FC_DATA_ROOT/task18_preflight_673aac7"
for arm in Mask75-seed{11,12,13} KFull-seed{12,13} KSelect-seed{12,13} KRandom-seed{12,13}; do
 while [[ ! -f "$b/$arm/train/done.json" ]]; do sleep 60; done
 python -c 'import json,sys; assert json.load(open(sys.argv[1]))==dict(epoch=20,updates=82260)' "$b/$arm/train/done.json"
 while [[ $(df -Pk "$b" | tail -1 | awk '{print $4}') -lt 3145728 ]]; do sleep 60; done
 for t in asd adhd sz_cobre sz_ucla sz_pooled; do
  PYTHONPATH="$trainpath" nice -n 15 python "$d/extract5.py" "$arm" "$t"
  nice -n 15 python "$b/code/readouts.py" fit "$arm" "$t"
 done
 nice -n 15 python "$b/code/readouts.py" "$arm"
 nice -n 15 python "$b/code/sites_full.py" "$arm"
done
